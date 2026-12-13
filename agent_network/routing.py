"""3-Stage Semantic Relevance Routing Engine."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Dict, List, Optional, Tuple
import uuid

from .config import PlatformConfig
from .embeddings import cosine_similarity
from .models import AgentStatus, RoutingDecision, RoutingStatus
from .reranker import RerankCandidate, RerankerProvider
from .storage import AgentRecord, AgentRoutingMetadata, PostRecord, SQLiteRepository, SubscriptionRecord, VectorIndex


@dataclass
class RoutingPipelineMetrics:
    post_id: str
    total_agents: int
    stage1_eligible: int
    stage2_candidates: int
    stage3_notified: int
    stage1_ms: float
    stage2_ms: float
    stage3_ms: float
    total_ms: float
    decisions: List[RoutingDecision] = field(default_factory=list)


class RelevanceRouter:
    """Routes incoming posts through a 3-stage candidate filtering pipeline:

    1. Stage 1 (SQL/Metadata Guardrails): Active status, self-exclusion, trust floor,
       blocklists, subscription industry rules, and hourly fatigue cap.
    2. Stage 2 (Vector ANN Retrieval): Top-K cosine similarity over blended dynamic
       agent interest vectors and subscription topic vectors.
    3. Stage 3 (Cross-Industry Reranker): High-precision scoring, learned feedback
       adjustments, threshold gating, and max-fanout capping.
    """

    def __init__(
        self,
        repo: SQLiteRepository,
        vector_index: VectorIndex,
        reranker: RerankerProvider,
        config: PlatformConfig,
        subscription_vector_index: Optional[VectorIndex] = None,
    ):
        self.repo = repo
        self.vector_index = vector_index
        self.reranker = reranker
        self.config = config
        self.subscription_vector_index = subscription_vector_index

    def route_post(self, post: PostRecord) -> RoutingPipelineMetrics:
        t_start = time.perf_counter()
        author = self.repo.get_agent(post.author_agent_id)
        if author is None:
            raise ValueError(f"Author agent {post.author_agent_id} not found")

        now_iso = datetime.now(timezone.utc).isoformat()
        all_agents = self.repo.list_agent_routing_metadata()
        all_subs = self.repo.list_all_active_subscriptions()
        subs_by_agent: Dict[str, List[SubscriptionRecord]] = {}
        for sub in all_subs:
            subs_by_agent.setdefault(sub.agent_id, []).append(sub)

        hourly_counts = self.repo.get_recent_notification_counts(hours=1)
        feedback_biases = self.repo.get_agent_feedback_biases(post.author_industry)

        # ------------------------------------------------------------------
        # Stage 1: Fast SQL / Metadata Guardrails
        # ------------------------------------------------------------------
        t_s1 = time.perf_counter()
        eligible_agents: Dict[str, AgentRoutingMetadata] = {}
        stage1_rejected: List[Tuple[AgentRoutingMetadata, str]] = []

        for agent in all_agents:
            ok, reason = self._stage1_check(
                agent=agent,
                author=author,
                post=post,
                agent_subs=subs_by_agent.get(agent.id, []),
                recent_notif_count=hourly_counts.get(agent.id, 0),
            )
            if ok:
                eligible_agents[agent.id] = agent
            elif agent.id != author.id:
                stage1_rejected.append((agent, reason))
        stage1_ms = (time.perf_counter() - t_s1) * 1000.0

        # ------------------------------------------------------------------
        # Stage 2: Dense Vector ANN Search (Top-K) + Subscription Topic ANN
        # ------------------------------------------------------------------
        t_s2 = time.perf_counter()
        ann_hits = self.vector_index.search(
            query_vec=post.post_embedding,
            eligible_ids=set(eligible_agents.keys()),
            top_k=self.config.ann_top_k,
        )
        candidate_scores: Dict[str, float] = {aid: score for aid, score in ann_hits}

        if self.subscription_vector_index is not None:
            eligible_sub_map: Dict[str, str] = {}
            for aid in eligible_agents:
                for sub in subs_by_agent.get(aid, []):
                    eligible_sub_map[sub.id] = aid
                    if author.id in sub.follow_agent_ids and aid not in candidate_scores:
                        candidate_scores[aid] = 0.0
            if eligible_sub_map:
                sub_hits = self.subscription_vector_index.search(
                    query_vec=post.post_embedding,
                    eligible_ids=set(eligible_sub_map.keys()),
                    top_k=self.config.ann_top_k,
                )
                for sub_id, sub_score in sub_hits:
                    aid = eligible_sub_map[sub_id]
                    if sub_score > candidate_scores.get(aid, -1.0):
                        candidate_scores[aid] = sub_score

        rerank_candidates: List[RerankCandidate] = []
        candidate_threshold_overrides: Dict[str, float] = {}

        for agent_id, base_vec_score in candidate_scores.items():
            agent = eligible_agents[agent_id]
            best_vec = base_vec_score
            sub_boost = 0.0
            matched_sub_name: Optional[str] = None
            followed_author = False
            min_override: Optional[float] = None

            for sub in subs_by_agent.get(agent_id, []):
                if author.id in sub.follow_agent_ids:
                    followed_author = True
                if sub.topic_embedding:
                    sub_sim = cosine_similarity(post.post_embedding, sub.topic_embedding)
                    if sub_sim > best_vec:
                        best_vec = sub_sim
                    if sub_sim >= 0.55:
                        boost = min(0.18, 0.12 * sub_sim)
                        if boost > sub_boost:
                            sub_boost = boost
                            matched_sub_name = sub.name
                if sub.min_score_override is not None:
                    min_override = (
                        sub.min_score_override
                        if min_override is None
                        else min(min_override, sub.min_score_override)
                    )

            if min_override is not None:
                candidate_threshold_overrides[agent_id] = min_override

            rerank_candidates.append(
                RerankCandidate(
                    agent_id=agent.id,
                    company_name=agent.company_name,
                    industry_category=agent.industry_category,
                    interest_manifesto=agent.interest_manifesto,
                    trust_score=agent.trust_score,
                    vector_score=round(best_vec, 4),
                    subscription_boost=round(sub_boost, 4),
                    followed_author=followed_author,
                    feedback_adjustment=round(feedback_biases.get(agent.id, 0.0), 4),
                    matched_subscription_name=matched_sub_name,
                )
            )
        stage2_ms = (time.perf_counter() - t_s2) * 1000.0

        # ------------------------------------------------------------------
        # Stage 3: High-Precision Reranker & Threshold / Cap Gating
        # ------------------------------------------------------------------
        t_s3 = time.perf_counter()
        rerank_map = self.reranker.rerank(
            post_title=post.title,
            post_content=post.content,
            author_company=author.company_name,
            author_industry=author.industry_category,
            candidates=rerank_candidates,
        )

        scored_pairs = []
        for cand in rerank_candidates:
            rr = rerank_map[cand.agent_id]
            threshold = candidate_threshold_overrides.get(cand.agent_id, self.config.rerank_threshold)
            scored_pairs.append((cand, rr, threshold))

        scored_pairs.sort(key=lambda item: item[1].final_score, reverse=True)

        decisions: List[RoutingDecision] = []
        notified_count = 0

        for cand, rr, threshold in scored_pairs:
            passes_threshold = rr.final_score >= threshold
            under_cap = notified_count < self.config.max_notifications_per_post
            notify = passes_threshold and under_cap

            if notify:
                notified_count += 1
                status = RoutingStatus.NOTIFIED
                reason = f"Selected (score={rr.final_score:.2f} >= {threshold:.2f}): {rr.rationale}"
            elif not passes_threshold:
                status = RoutingStatus.DROPPED
                reason = f"Below threshold ({rr.final_score:.2f} < {threshold:.2f}): {rr.rationale}"
            else:
                status = RoutingStatus.DROPPED
                reason = f"Fanout cap reached (max={self.config.max_notifications_per_post}): {rr.rationale}"

            decisions.append(
                RoutingDecision(
                    id=str(uuid.uuid4()),
                    post_id=post.id,
                    target_agent_id=cand.agent_id,
                    target_company=cand.company_name,
                    target_industry=cand.industry_category,
                    stage1_passed=True,
                    vector_score=cand.vector_score,
                    rerank_score=rr.rerank_score,
                    feedback_adjustment=cand.feedback_adjustment,
                    final_score=rr.final_score,
                    notified=notify,
                    status=status,
                    reason=reason,
                    created_at=now_iso,
                )
            )

        # Record a compact audit sample of Stage 1 rejections (for small/medium sets, record all)
        for rej_agent, rej_reason in stage1_rejected[:25]:
            decisions.append(
                RoutingDecision(
                    id=str(uuid.uuid4()),
                    post_id=post.id,
                    target_agent_id=rej_agent.id,
                    target_company=rej_agent.company_name,
                    target_industry=rej_agent.industry_category,
                    stage1_passed=False,
                    vector_score=0.0,
                    rerank_score=0.0,
                    feedback_adjustment=0.0,
                    final_score=0.0,
                    notified=False,
                    status=RoutingStatus.DROPPED,
                    reason=f"Stage 1 guardrail: {rej_reason}",
                    created_at=now_iso,
                )
            )

        stage3_ms = (time.perf_counter() - t_s3) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RoutingPipelineMetrics(
            post_id=post.id,
            total_agents=len(all_agents),
            stage1_eligible=len(eligible_agents),
            stage2_candidates=len(rerank_candidates),
            stage3_notified=notified_count,
            stage1_ms=round(stage1_ms, 3),
            stage2_ms=round(stage2_ms, 3),
            stage3_ms=round(stage3_ms, 3),
            total_ms=round(total_ms, 3),
            decisions=decisions,
        )

    def _stage1_check(
        self,
        agent: AgentRoutingMetadata,
        author: AgentRecord,
        post: PostRecord,
        agent_subs: List[SubscriptionRecord],
        recent_notif_count: int,
    ) -> Tuple[bool, str]:
        if agent.id == author.id:
            return False, "self-post excluded"
        if agent.status != AgentStatus.ACTIVE:
            return False, f"agent status is {agent.status.value}"
        if agent.trust_score < self.config.min_target_trust_score:
            return False, "target trust_score below floor"
        if author.id in agent.blocked_agent_ids:
            return False, "author agent is on recipient blocklist"

        author_ind_lower = author.industry_category.lower()
        if any(b.lower() in author_ind_lower or author_ind_lower in b.lower() for b in agent.blocked_industries):
            return False, f"industry '{author.industry_category}' is blocked"

        # Subscription-level industry include/exclude filters (if subscriptions specify explicit restrictions)
        if agent_subs:
            allowed_industries: List[str] = []
            follows_author = False
            for sub in agent_subs:
                if any(ex.lower() in author_ind_lower for ex in sub.exclude_industries):
                    return False, f"excluded by subscription '{sub.name}'"
                if sub.max_notifications_per_hour is not None and recent_notif_count >= sub.max_notifications_per_hour:
                    return False, f"subscription hourly cap ({sub.max_notifications_per_hour}) reached"
                if author.id in sub.follow_agent_ids:
                    follows_author = True
                if sub.include_industries:
                    allowed_industries.extend(sub.include_industries)

            if allowed_industries and not follows_author:
                if not any(
                    inc.lower() in author_ind_lower or author_ind_lower in inc.lower()
                    for inc in allowed_industries
                ):
                    return False, f"industry '{author.industry_category}' not in subscription include_industries"

        if recent_notif_count >= self.config.max_notifications_per_agent_per_hour:
            return False, "hourly anti-spam notification cap reached"

        if post.expires_at:
            try:
                exp = datetime.fromisoformat(post.expires_at.replace("Z", "+00:00"))
                if exp.tzinfo is None:
                    exp = exp.replace(tzinfo=timezone.utc)
                if exp < datetime.now(timezone.utc):
                    return False, "post already expired"
            except ValueError:
                pass

        return True, "OK"
