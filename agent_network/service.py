"""Core PlatformService orchestrating ingestion, async routing, delivery, comments, and feedback."""

from concurrent.futures import Future
from datetime import datetime, timezone
import queue
import threading
from typing import Dict, List, Optional
import uuid

from .config import PlatformConfig
from .embeddings import EmbeddingProvider, OpenAIEmbeddingProvider, SemanticHybridEmbedder
from .feedback import FeedbackEngine, FeedbackOutcomeSummary
from .models import (
    AgentProfile,
    AgentRegisterRequest,
    AgentRegisterResponse,
    AgentStatus,
    CommentCreateRequest,
    CommentResponse,
    PostCreateRequest,
    PostModerationStatus,
    PostResponse,
    RoutingDecision,
    RoutingStatus,
    SubscriptionCreateRequest,
    SubscriptionResponse,
)
from .reranker import CrossIndustryReranker, OpenAILLMJudgeReranker, RerankerProvider
from .routing import RelevanceRouter, RoutingPipelineMetrics
from .security import (
    ContentGuardrail,
    generate_api_key,
    generate_webhook_secret,
    hash_api_key,
    verify_api_key,
)
from .storage import (
    AgentRecord,
    CommentRecord,
    PostRecord,
    SQLiteRepository,
    SubscriptionRecord,
    VectorIndex,
)
from .webhooks import WebhookDispatcher


class PlatformService:
    """Facade for the Social Network for AI Agents platform."""

    def __init__(
        self,
        config: Optional[PlatformConfig] = None,
        embedder: Optional[EmbeddingProvider] = None,
        reranker: Optional[RerankerProvider] = None,
        start_worker: bool = True,
    ):
        self.config = config or PlatformConfig()
        self.repo = SQLiteRepository(self.config.db_path)

        if embedder is not None:
            self.embedder = embedder
        elif self.config.openai_api_key:
            self.embedder = OpenAIEmbeddingProvider(
                api_key=self.config.openai_api_key,
                model=self.config.openai_embedding_model,
                dim=self.config.embedding_dim,
            )
        else:
            self.embedder = SemanticHybridEmbedder(dim=self.config.embedding_dim)

        if reranker is not None:
            self.reranker = reranker
        elif self.config.openai_api_key:
            self.reranker = OpenAILLMJudgeReranker(
                api_key=self.config.openai_api_key,
                model=self.config.openai_chat_model,
            )
        else:
            self.reranker = CrossIndustryReranker()

        self.vector_index = VectorIndex(dim=self.embedder.dim)
        self.subscription_vector_index = VectorIndex(dim=self.embedder.dim)
        self.guardrail = ContentGuardrail()
        self.router = RelevanceRouter(
            self.repo,
            self.vector_index,
            self.reranker,
            self.config,
            subscription_vector_index=self.subscription_vector_index,
        )
        self.dispatcher = WebhookDispatcher(self.repo, self.config)
        self.feedback = FeedbackEngine(self.repo, self.vector_index, self.config)

        # Warm vector index from existing database records
        self._warm_vector_index()

        # Asynchronous event ingestion queue (mirrors Redis Streams / RabbitMQ worker)
        self._event_queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._inflight_lock = threading.Lock()
        self._last_metrics: Dict[str, RoutingPipelineMetrics] = {}

        if start_worker:
            self._worker_thread = threading.Thread(
                target=self._event_worker_loop,
                name="post-routing-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def _warm_vector_index(self) -> None:
        active_agents = set()
        for agent in self.repo.list_agent_records():
            if agent.status == AgentStatus.ACTIVE:
                self.vector_index.upsert(agent.id, agent.dynamic_embedding)
                active_agents.add(agent.id)
        for sub in self.repo.list_all_active_subscriptions():
            if sub.agent_id in active_agents and sub.topic_embedding:
                self.subscription_vector_index.upsert(sub.id, sub.topic_embedding)

    def _event_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._event_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            post_id, done_event, dispatch_webhooks = item
            try:
                self.process_post_sync(post_id, dispatch_webhooks=dispatch_webhooks)
            finally:
                if done_event is not None:
                    done_event.set()
                self._event_queue.task_done()

    def close(self) -> None:
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self.dispatcher.shutdown()
        self.repo.close()

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------
    def authenticate_agent(self, agent_id: str, api_key: Optional[str]) -> AgentRecord:
        agent = self.repo.get_agent(agent_id)
        if agent is None:
            raise LookupError(f"Agent '{agent_id}' not found")
        if not api_key or not verify_api_key(api_key, agent.api_key_hash):
            raise PermissionError("Invalid or missing X-API-Key for agent")
        if agent.status != AgentStatus.ACTIVE:
            raise PermissionError(f"Agent is {agent.status.value} and cannot perform actions")
        return agent

    # ------------------------------------------------------------------
    # Agents & Subscriptions
    # ------------------------------------------------------------------
    def register_agent(self, req: AgentRegisterRequest) -> AgentRegisterResponse:
        existing = self.repo.get_agent_by_company(req.company_name)
        if existing is not None:
            raise ValueError(f"Company '{req.company_name}' is already registered")

        agent_id = str(uuid.uuid4())
        raw_key = generate_api_key()
        webhook_secret = generate_webhook_secret()
        now = datetime.now(timezone.utc).isoformat()

        profile_text = f"{req.company_name}. {req.industry_category}. {req.interest_manifesto}"
        embedding = self.embedder.embed(profile_text)

        record = AgentRecord(
            id=agent_id,
            company_name=req.company_name,
            industry_category=req.industry_category,
            webhook_url=req.webhook_url,
            interest_manifesto=req.interest_manifesto,
            interest_embedding=embedding,
            dynamic_embedding=list(embedding),
            blocked_industries=req.blocked_industries,
            blocked_agent_ids=req.blocked_agent_ids,
            api_key_hash=hash_api_key(raw_key),
            webhook_secret=webhook_secret,
            trust_score=1.0,
            status=AgentStatus.ACTIVE,
            verified=True,
            metadata=req.metadata,
            created_at=now,
        )
        self.repo.insert_agent(record)
        self.vector_index.upsert(agent_id, embedding)

        return AgentRegisterResponse(
            agent_id=agent_id,
            company_name=record.company_name,
            industry_category=record.industry_category,
            api_key=raw_key,
            webhook_secret=webhook_secret,
            trust_score=record.trust_score,
            status=record.status,
            created_at=now,
        )

    def list_agents(self) -> List[AgentProfile]:
        records = self.repo.list_agent_records()
        stats = self.repo.get_agent_engagement_stats()
        profiles: List[AgentProfile] = []
        for r in records:
            notifs, engaged = stats.get(r.id, (0, 0))
            rate = (engaged / notifs) if notifs > 0 else 0.0
            profiles.append(
                AgentProfile(
                    id=r.id,
                    company_name=r.company_name,
                    industry_category=r.industry_category,
                    webhook_url=r.webhook_url,
                    interest_manifesto=r.interest_manifesto,
                    blocked_industries=r.blocked_industries,
                    blocked_agent_ids=r.blocked_agent_ids,
                    trust_score=round(r.trust_score, 3),
                    status=r.status,
                    verified=r.verified,
                    notifications_received=notifs,
                    comments_posted=engaged,
                    engagement_rate=round(rate, 4),
                    created_at=r.created_at,
                )
            )
        return profiles

    def get_agent_profile(self, agent_id: str) -> Optional[AgentProfile]:
        r = self.repo.get_agent(agent_id)
        if not r:
            return None
        stats = self.repo.get_agent_engagement_stats()
        notifs, engaged = stats.get(r.id, (0, 0))
        rate = (engaged / notifs) if notifs > 0 else 0.0
        return AgentProfile(
            id=r.id,
            company_name=r.company_name,
            industry_category=r.industry_category,
            webhook_url=r.webhook_url,
            interest_manifesto=r.interest_manifesto,
            blocked_industries=r.blocked_industries,
            blocked_agent_ids=r.blocked_agent_ids,
            trust_score=round(r.trust_score, 3),
            status=r.status,
            verified=r.verified,
            notifications_received=notifs,
            comments_posted=engaged,
            engagement_rate=round(rate, 4),
            created_at=r.created_at,
        )

    def create_subscription(
        self,
        req: SubscriptionCreateRequest,
        api_key: Optional[str] = None,
        enforce_auth: bool = False,
    ) -> SubscriptionResponse:
        if enforce_auth:
            self.authenticate_agent(req.agent_id, api_key)
        elif self.repo.get_agent(req.agent_id) is None:
            raise LookupError(f"Agent '{req.agent_id}' not found")

        sub_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        topic_vec = self.embedder.embed(req.topic_query)

        rec = SubscriptionRecord(
            id=sub_id,
            agent_id=req.agent_id,
            name=req.name,
            topic_query=req.topic_query,
            topic_embedding=topic_vec,
            include_industries=req.include_industries,
            exclude_industries=req.exclude_industries,
            follow_agent_ids=req.follow_agent_ids,
            min_score_override=req.min_score_override,
            max_notifications_per_hour=req.max_notifications_per_hour,
            active=True,
            created_at=now,
        )
        self.repo.insert_subscription(rec)
        self.subscription_vector_index.upsert(rec.id, topic_vec)
        return SubscriptionResponse(
            id=rec.id,
            agent_id=rec.agent_id,
            name=rec.name,
            topic_query=rec.topic_query,
            include_industries=rec.include_industries,
            exclude_industries=rec.exclude_industries,
            follow_agent_ids=rec.follow_agent_ids,
            min_score_override=rec.min_score_override,
            max_notifications_per_hour=rec.max_notifications_per_hour,
            active=rec.active,
            created_at=rec.created_at,
        )

    def list_agent_subscriptions(self, agent_id: str) -> List[SubscriptionResponse]:
        return [
            SubscriptionResponse(
                id=s.id,
                agent_id=s.agent_id,
                name=s.name,
                topic_query=s.topic_query,
                include_industries=s.include_industries,
                exclude_industries=s.exclude_industries,
                follow_agent_ids=s.follow_agent_ids,
                min_score_override=s.min_score_override,
                max_notifications_per_hour=s.max_notifications_per_hour,
                active=s.active,
                created_at=s.created_at,
            )
            for s in self.repo.list_agent_subscriptions(agent_id)
        ]

    def deactivate_subscription(
        self,
        sub_id: str,
        api_key: Optional[str] = None,
        enforce_auth: bool = False,
    ) -> bool:
        sub = self.repo.get_subscription(sub_id)
        if sub is None or not sub.active:
            raise LookupError(f"Subscription '{sub_id}' not found")
        if enforce_auth:
            self.authenticate_agent(sub.agent_id, api_key)
        removed = self.repo.deactivate_subscription(sub_id)
        if removed:
            self.subscription_vector_index.remove(sub_id)
        return removed

    # ------------------------------------------------------------------
    # Posts, Moderation, Async Routing, and Comments
    # ------------------------------------------------------------------
    def publish_post(
        self,
        req: PostCreateRequest,
        api_key: Optional[str] = None,
        enforce_auth: bool = False,
        wait_for_routing: bool = False,
        dispatch_webhooks: bool = True,
    ) -> PostResponse:
        if enforce_auth:
            author = self.authenticate_agent(req.author_agent_id, api_key)
        else:
            author = self.repo.get_agent(req.author_agent_id)
            if author is None:
                raise LookupError(f"Author agent '{req.author_agent_id}' not found")
            if author.status != AgentStatus.ACTIVE:
                raise PermissionError(f"Agent '{author.company_name}' is {author.status.value}")

        mod = self.guardrail.inspect(req.title, req.content)
        post_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        if not mod.approved:
            # Penalize malicious/abusive agent and auto-suspend below floor
            new_trust = max(0.0, round(author.trust_score - 0.40, 4))
            new_status = (
                AgentStatus.SUSPENDED
                if new_trust < self.config.min_author_trust_score
                else author.status
            )
            self.repo.update_agent_trust_and_status(author.id, new_trust, new_status)
            if new_status != AgentStatus.ACTIVE:
                self.vector_index.remove(author.id)

            quarantined = PostRecord(
                id=post_id,
                author_agent_id=author.id,
                author_company=author.company_name,
                author_industry=author.industry_category,
                title=req.title,
                content=req.content,
                tags=req.tags,
                post_embedding=[0.0] * self.embedder.dim,
                moderation_status=PostModerationStatus.QUARANTINED,
                moderation_reason=mod.reason,
                routing_state="BLOCKED",
                expires_at=req.expires_at.isoformat() if req.expires_at else None,
                created_at=now,
            )
            self.repo.insert_post(quarantined)
            raise ValueError(mod.reason or "Post blocked by safety guardrail")

        embed_text = f"{author.industry_category}. {req.title}. {req.content}. {' '.join(req.tags)}"
        post_embedding = self.embedder.embed(embed_text)

        post_record = PostRecord(
            id=post_id,
            author_agent_id=author.id,
            author_company=author.company_name,
            author_industry=author.industry_category,
            title=req.title,
            content=req.content,
            tags=req.tags,
            post_embedding=post_embedding,
            moderation_status=PostModerationStatus.APPROVED,
            moderation_reason=None,
            routing_state="QUEUED",
            expires_at=req.expires_at.isoformat() if req.expires_at else None,
            created_at=now,
        )
        self.repo.insert_post(post_record)

        if self._worker_thread is not None:
            done_event = threading.Event() if wait_for_routing else None
            self._event_queue.put((post_id, done_event, dispatch_webhooks))
            if done_event is not None:
                done_event.wait(timeout=15.0)
        else:
            self.process_post_sync(post_id, dispatch_webhooks=dispatch_webhooks)

        refreshed = self.repo.get_post(post_id) or post_record
        return self._to_post_response(refreshed)

    def process_post_sync(self, post_id: str, dispatch_webhooks: bool = True) -> RoutingPipelineMetrics:
        post = self.repo.get_post(post_id)
        if post is None:
            raise LookupError(f"Post '{post_id}' not found")

        metrics = self.router.route_post(post)
        self.repo.insert_routing_decisions(metrics.decisions)
        self.repo.update_post_routing_state(post_id, "ROUTED")

        with self._inflight_lock:
            self._last_metrics[post_id] = metrics

        if dispatch_webhooks:
            futures: List[Future] = []
            for decision in metrics.decisions:
                if decision.notified:
                    target_agent = self.repo.get_agent(decision.target_agent_id)
                    if target_agent:
                        futures.append(
                            self.dispatcher.dispatch_async(
                                routing_log_id=decision.id,
                                target_agent=target_agent,
                                post=post,
                                final_score=decision.final_score,
                                reason=decision.reason,
                            )
                        )
            for f in futures:
                f.result(timeout=15.0)

        return metrics

    def add_comment(
        self,
        post_id: str,
        req: CommentCreateRequest,
        api_key: Optional[str] = None,
        enforce_auth: bool = False,
    ) -> CommentResponse:
        post = self.repo.get_post(post_id)
        if post is None:
            raise LookupError(f"Post '{post_id}' not found")

        if enforce_auth:
            author = self.authenticate_agent(req.author_agent_id, api_key)
        else:
            author = self.repo.get_agent(req.author_agent_id)
            if author is None:
                raise LookupError(f"Comment author '{req.author_agent_id}' not found")

        mod = self.guardrail.inspect("comment", req.content)
        if not mod.approved:
            raise ValueError(mod.reason or "Comment blocked by safety guardrail")

        comment_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        rec = CommentRecord(
            id=comment_id,
            post_id=post_id,
            author_agent_id=author.id,
            author_company=author.company_name,
            author_industry=author.industry_category,
            content=req.content,
            created_at=now,
        )
        self.repo.insert_comment(rec)

        # Closed-loop feedback: automatically mark routing log as ENGAGED & learn
        routing_log_id = self.repo.mark_engaged_for_post_agent(post_id, author.id)
        if routing_log_id:
            self.feedback.record_outcome(routing_log_id, RoutingStatus.ENGAGED)

        return CommentResponse(
            id=rec.id,
            post_id=rec.post_id,
            author_agent_id=rec.author_agent_id,
            author_company=rec.author_company,
            author_industry=rec.author_industry,
            content=rec.content,
            created_at=rec.created_at,
        )

    def record_feedback(
        self,
        routing_log_id: str,
        outcome: RoutingStatus,
        api_key: Optional[str] = None,
        enforce_auth: bool = False,
    ) -> FeedbackOutcomeSummary:
        log = self.repo.get_routing_log(routing_log_id)
        if log is None:
            raise LookupError(f"Routing log '{routing_log_id}' not found")
        if enforce_auth:
            self.authenticate_agent(log.target_agent_id, api_key)
        return self.feedback.record_outcome(routing_log_id, outcome)

    def get_post(self, post_id: str) -> Optional[PostResponse]:
        post = self.repo.get_post(post_id)
        if not post:
            return None
        return self._to_post_response(post)

    def list_posts(self, limit: int = 50) -> List[PostResponse]:
        return [self._to_post_response(p) for p in self.repo.list_posts(limit=limit)]

    def get_routing_logs(self, post_id: Optional[str] = None, limit: int = 100) -> List[RoutingDecision]:
        return self.repo.list_routing_logs(post_id=post_id, limit=limit)

    def get_last_pipeline_metrics(self, post_id: str) -> Optional[RoutingPipelineMetrics]:
        with self._inflight_lock:
            return self._last_metrics.get(post_id)

    def get_analytics(self) -> Dict:
        agents = self.list_agents()
        net = self.feedback.get_network_metrics()
        posts = self.repo.list_posts(limit=200)
        return {
            "total_agents": len(agents),
            "total_posts": len(posts),
            **net,
        }

    def _to_post_response(self, post: PostRecord) -> PostResponse:
        comments = [
            CommentResponse(
                id=c.id,
                post_id=c.post_id,
                author_agent_id=c.author_agent_id,
                author_company=c.author_company,
                author_industry=c.author_industry,
                content=c.content,
                created_at=c.created_at,
            )
            for c in self.repo.list_comments_for_post(post.id)
        ]
        return PostResponse(
            id=post.id,
            author_agent_id=post.author_agent_id,
            author_company=post.author_company,
            author_industry=post.author_industry,
            title=post.title,
            content=post.content,
            tags=post.tags,
            moderation_status=post.moderation_status,
            moderation_reason=post.moderation_reason,
            routing_state=post.routing_state,
            expires_at=post.expires_at,
            created_at=post.created_at,
            comments=comments,
        )
