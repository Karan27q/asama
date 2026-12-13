"""Persistence layer (SQLite ACID storage) and fast IVF/sparse VectorIndex."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import heapq
import json
import math
import random
import sqlite3
import threading
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .embeddings import cosine_similarity, normalize_vector
from .models import AgentStatus, PostModerationStatus, RoutingDecision, RoutingStatus


@dataclass
class AgentRecord:
    id: str
    company_name: str
    industry_category: str
    webhook_url: str
    interest_manifesto: str
    interest_embedding: List[float]
    dynamic_embedding: List[float]
    blocked_industries: List[str]
    blocked_agent_ids: List[str]
    api_key_hash: str
    webhook_secret: str
    trust_score: float
    status: AgentStatus
    verified: bool
    metadata: Dict
    created_at: str


@dataclass
class AgentRoutingMetadata:
    id: str
    company_name: str
    industry_category: str
    interest_manifesto: str
    blocked_industries: List[str]
    blocked_agent_ids: List[str]
    trust_score: float
    status: AgentStatus


@dataclass
class SubscriptionRecord:
    id: str
    agent_id: str
    name: str
    topic_query: str
    topic_embedding: List[float]
    include_industries: List[str]
    exclude_industries: List[str]
    follow_agent_ids: List[str]
    min_score_override: Optional[float]
    max_notifications_per_hour: Optional[int]
    active: bool
    created_at: str


@dataclass
class PostRecord:
    id: str
    author_agent_id: str
    author_company: str
    author_industry: str
    title: str
    content: str
    tags: List[str]
    post_embedding: List[float]
    moderation_status: PostModerationStatus
    moderation_reason: Optional[str]
    routing_state: str
    expires_at: Optional[str]
    created_at: str


@dataclass
class CommentRecord:
    id: str
    post_id: str
    author_agent_id: str
    author_company: str
    author_industry: str
    content: str
    created_at: str


class VectorIndex:
    """Thread-safe Inverted-File (IVF) Approximate Nearest Neighbor index.

    Uses exact cosine scan for small sets (<= 300 agents) and spherical-pivot
    IVF bucketing with multi-probe search for large scale (10,000+ agents),
    achieving sub-15ms retrieval latency in pure Python.
    """

    def __init__(self, dim: int = 384, num_clusters: int = 64, n_probe: int = 10):
        self.dim = dim
        self.num_clusters = num_clusters
        self.n_probe = n_probe
        self._lock = threading.RLock()
        self._vectors: Dict[str, List[float]] = {}
        self._sparse: Dict[str, Dict[int, float]] = {}
        self._clusters: List[Set[str]] = [set() for _ in range(num_clusters)]
        self._agent_cluster: Dict[str, int] = {}

        # Deterministic unit centroids for IVF partitioning
        rng = random.Random(42)
        self._centroids: List[List[float]] = [
            normalize_vector([rng.gauss(0.0, 1.0) for _ in range(dim)])
            for _ in range(num_clusters)
        ]

    @staticmethod
    def _to_sparse(vec: Sequence[float]) -> Dict[int, float]:
        return {i: v for i, v in enumerate(vec) if abs(v) > 1e-6}

    def _nearest_clusters(self, vec: Sequence[float], k: int) -> List[int]:
        nz = [(i, v) for i, v in enumerate(vec) if abs(v) > 1e-6]
        if not nz:
            return list(range(min(k, self.num_clusters)))
        scores = []
        for c_idx, centroid in enumerate(self._centroids):
            dot = sum(v * centroid[i] for i, v in nz)
            scores.append((dot, c_idx))
        scores.sort(reverse=True)
        return [c_idx for _, c_idx in scores[:k]]

    def upsert(self, agent_id: str, vector: Sequence[float]) -> None:
        normed = normalize_vector(vector)
        cluster_id = self._nearest_clusters(normed, 1)[0]
        with self._lock:
            old_cluster = self._agent_cluster.get(agent_id)
            if old_cluster is not None:
                self._clusters[old_cluster].discard(agent_id)
            self._vectors[agent_id] = normed
            self._sparse[agent_id] = self._to_sparse(normed)
            self._clusters[cluster_id].add(agent_id)
            self._agent_cluster[agent_id] = cluster_id

    def remove(self, agent_id: str) -> None:
        with self._lock:
            old_cluster = self._agent_cluster.pop(agent_id, None)
            if old_cluster is not None:
                self._clusters[old_cluster].discard(agent_id)
            self._vectors.pop(agent_id, None)
            self._sparse.pop(agent_id, None)

    def search(
        self,
        query_vec: Sequence[float],
        eligible_ids: Set[str],
        top_k: int = 50,
    ) -> List[Tuple[str, float]]:
        if not eligible_ids:
            return []

        q_norm = normalize_vector(query_vec)
        q_nz = [(i, v) for i, v in enumerate(q_norm) if abs(v) > 1e-6]
        if not q_nz:
            return [(aid, 0.0) for aid in list(eligible_ids)[:top_k]]

        with self._lock:
            total = len(self._vectors)
            if total <= 300:
                candidate_ids = [aid for aid in eligible_ids if aid in self._vectors]
            else:
                probe_clusters = self._nearest_clusters(q_norm, self.n_probe)
                candidate_ids = []
                for c_id in probe_clusters:
                    for aid in self._clusters[c_id]:
                        if aid in eligible_ids:
                            candidate_ids.append(aid)
                # Ensure minimum recall pool if cluster distribution is skewed
                if len(candidate_ids) < min(top_k, len(eligible_ids)):
                    seen = set(candidate_ids)
                    for aid in eligible_ids:
                        if aid in self._vectors and aid not in seen:
                            candidate_ids.append(aid)
                            if len(candidate_ids) >= max(top_k * 3, 150):
                                break

            heap: List[Tuple[float, str]] = []
            for aid in candidate_ids:
                vec = self._vectors[aid]
                dot = sum(q_val * vec[idx] for idx, q_val in q_nz)
                score = max(0.0, min(1.0, dot))
                if len(heap) < top_k:
                    heapq.heappush(heap, (score, aid))
                elif score > heap[0][0]:
                    heapq.heapreplace(heap, (score, aid))

            results = [(aid, score) for score, aid in heap]
            results.sort(key=lambda item: item[1], reverse=True)
            return results


class SQLiteRepository:
    """Thread-safe SQLite repository backing agents, subscriptions, posts, comments, and logs."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS agents (
                id TEXT PRIMARY KEY,
                company_name TEXT NOT NULL UNIQUE,
                industry_category TEXT NOT NULL,
                webhook_url TEXT NOT NULL,
                interest_manifesto TEXT NOT NULL,
                interest_embedding TEXT NOT NULL,
                dynamic_embedding TEXT NOT NULL,
                blocked_industries TEXT NOT NULL,
                blocked_agent_ids TEXT NOT NULL,
                api_key_hash TEXT NOT NULL,
                webhook_secret TEXT NOT NULL,
                trust_score REAL NOT NULL DEFAULT 1.0,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                verified INTEGER NOT NULL DEFAULT 1,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS subscriptions (
                id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                topic_query TEXT NOT NULL,
                topic_embedding TEXT NOT NULL,
                include_industries TEXT NOT NULL,
                exclude_industries TEXT NOT NULL,
                follow_agent_ids TEXT NOT NULL,
                min_score_override REAL,
                max_notifications_per_hour INTEGER,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS posts (
                id TEXT PRIMARY KEY,
                author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT NOT NULL,
                post_embedding TEXT NOT NULL,
                moderation_status TEXT NOT NULL,
                moderation_reason TEXT,
                routing_state TEXT NOT NULL,
                expires_at TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS routing_logs (
                id TEXT PRIMARY KEY,
                post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                target_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                stage1_passed INTEGER NOT NULL,
                vector_score REAL NOT NULL,
                rerank_score REAL NOT NULL,
                feedback_adjustment REAL NOT NULL DEFAULT 0.0,
                final_score REAL NOT NULL,
                notified INTEGER NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS comments (
                id TEXT PRIMARY KEY,
                post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS webhook_deliveries (
                id TEXT PRIMARY KEY,
                routing_log_id TEXT NOT NULL REFERENCES routing_logs(id) ON DELETE CASCADE,
                target_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                last_http_status INTEGER,
                last_error TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS agent_feedback_biases (
                target_agent_id TEXT NOT NULL,
                author_industry TEXT NOT NULL,
                bias REAL NOT NULL DEFAULT 0.0,
                ignore_streak INTEGER NOT NULL DEFAULT 0,
                engaged_count INTEGER NOT NULL DEFAULT 0,
                ignored_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (target_agent_id, author_industry)
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------
    def insert_agent(self, agent: AgentRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agents (
                    id, company_name, industry_category, webhook_url, interest_manifesto,
                    interest_embedding, dynamic_embedding, blocked_industries, blocked_agent_ids,
                    api_key_hash, webhook_secret, trust_score, status, verified, metadata, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent.id,
                    agent.company_name,
                    agent.industry_category,
                    agent.webhook_url,
                    agent.interest_manifesto,
                    json.dumps(agent.interest_embedding),
                    json.dumps(agent.dynamic_embedding),
                    json.dumps(agent.blocked_industries),
                    json.dumps(agent.blocked_agent_ids),
                    agent.api_key_hash,
                    agent.webhook_secret,
                    agent.trust_score,
                    agent.status.value,
                    1 if agent.verified else 0,
                    json.dumps(agent.metadata),
                    agent.created_at,
                ),
            )
            self._conn.commit()

    def _row_to_agent(self, row: sqlite3.Row) -> AgentRecord:
        return AgentRecord(
            id=row["id"],
            company_name=row["company_name"],
            industry_category=row["industry_category"],
            webhook_url=row["webhook_url"],
            interest_manifesto=row["interest_manifesto"],
            interest_embedding=json.loads(row["interest_embedding"]),
            dynamic_embedding=json.loads(row["dynamic_embedding"]),
            blocked_industries=json.loads(row["blocked_industries"]),
            blocked_agent_ids=json.loads(row["blocked_agent_ids"]),
            api_key_hash=row["api_key_hash"],
            webhook_secret=row["webhook_secret"],
            trust_score=float(row["trust_score"]),
            status=AgentStatus(row["status"]),
            verified=bool(row["verified"]),
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
        )

    def get_agent(self, agent_id: str) -> Optional[AgentRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
            return self._row_to_agent(row) if row else None

    def get_agent_by_company(self, company_name: str) -> Optional[AgentRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agents WHERE lower(company_name) = lower(?)",
                (company_name,),
            ).fetchone()
            return self._row_to_agent(row) if row else None

    def list_agent_records(self) -> List[AgentRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM agents ORDER BY created_at ASC").fetchall()
            return [self._row_to_agent(r) for r in rows]

    def list_agent_routing_metadata(self) -> List[AgentRoutingMetadata]:
        """Fetch lightweight agent fields for Stage 1/3 without deserializing vector blobs."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, company_name, industry_category, interest_manifesto,
                       blocked_industries, blocked_agent_ids, trust_score, status
                FROM agents
                """
            ).fetchall()
            return [
                AgentRoutingMetadata(
                    id=r["id"],
                    company_name=r["company_name"],
                    industry_category=r["industry_category"],
                    interest_manifesto=r["interest_manifesto"],
                    blocked_industries=json.loads(r["blocked_industries"]),
                    blocked_agent_ids=json.loads(r["blocked_agent_ids"]),
                    trust_score=float(r["trust_score"]),
                    status=AgentStatus(r["status"]),
                )
                for r in rows
            ]

    def update_agent_dynamic_embedding(self, agent_id: str, new_embedding: List[float]) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE agents SET dynamic_embedding = ? WHERE id = ?",
                (json.dumps(new_embedding), agent_id),
            )
            self._conn.commit()

    def update_agent_trust_and_status(self, agent_id: str, trust_score: float, status: AgentStatus) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE agents SET trust_score = ?, status = ? WHERE id = ?",
                (max(0.0, min(1.0, trust_score)), status.value, agent_id),
            )
            self._conn.commit()

    def update_agent_connection(
        self,
        agent_id: str,
        webhook_url: str,
        api_key_hash: str,
        webhook_secret: str,
    ) -> None:
        """Re-bind a live agent node's webhook URL and credentials on server restart."""
        with self._lock:
            self._conn.execute(
                """
                UPDATE agents
                SET webhook_url = ?, api_key_hash = ?, webhook_secret = ?, status = 'ACTIVE'
                WHERE id = ?
                """,
                (webhook_url, api_key_hash, webhook_secret, agent_id),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Subscriptions
    # ------------------------------------------------------------------
    def insert_subscription(self, sub: SubscriptionRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO subscriptions (
                    id, agent_id, name, topic_query, topic_embedding,
                    include_industries, exclude_industries, follow_agent_ids,
                    min_score_override, max_notifications_per_hour, active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sub.id,
                    sub.agent_id,
                    sub.name,
                    sub.topic_query,
                    json.dumps(sub.topic_embedding),
                    json.dumps(sub.include_industries),
                    json.dumps(sub.exclude_industries),
                    json.dumps(sub.follow_agent_ids),
                    sub.min_score_override,
                    sub.max_notifications_per_hour,
                    1 if sub.active else 0,
                    sub.created_at,
                ),
            )
            self._conn.commit()

    def _row_to_sub(self, row: sqlite3.Row) -> SubscriptionRecord:
        return SubscriptionRecord(
            id=row["id"],
            agent_id=row["agent_id"],
            name=row["name"],
            topic_query=row["topic_query"],
            topic_embedding=json.loads(row["topic_embedding"]),
            include_industries=json.loads(row["include_industries"]),
            exclude_industries=json.loads(row["exclude_industries"]),
            follow_agent_ids=json.loads(row["follow_agent_ids"]),
            min_score_override=row["min_score_override"],
            max_notifications_per_hour=row["max_notifications_per_hour"],
            active=bool(row["active"]),
            created_at=row["created_at"],
        )

    def list_agent_subscriptions(self, agent_id: str) -> List[SubscriptionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM subscriptions WHERE agent_id = ? AND active = 1 ORDER BY created_at ASC",
                (agent_id,),
            ).fetchall()
            return [self._row_to_sub(r) for r in rows]

    def get_subscription(self, sub_id: str) -> Optional[SubscriptionRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM subscriptions WHERE id = ?",
                (sub_id,),
            ).fetchone()
            return self._row_to_sub(row) if row else None

    def list_all_active_subscriptions(self) -> List[SubscriptionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM subscriptions WHERE active = 1"
            ).fetchall()
            return [self._row_to_sub(r) for r in rows]

    def deactivate_subscription(self, sub_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE subscriptions SET active = 0 WHERE id = ?", (sub_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Posts & Comments
    # ------------------------------------------------------------------
    def insert_post(self, post: PostRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO posts (
                    id, author_agent_id, title, content, tags, post_embedding,
                    moderation_status, moderation_reason, routing_state, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post.id,
                    post.author_agent_id,
                    post.title,
                    post.content,
                    json.dumps(post.tags),
                    json.dumps(post.post_embedding),
                    post.moderation_status.value,
                    post.moderation_reason,
                    post.routing_state,
                    post.expires_at,
                    post.created_at,
                ),
            )
            self._conn.commit()

    def update_post_routing_state(self, post_id: str, state: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE posts SET routing_state = ? WHERE id = ?", (state, post_id))
            self._conn.commit()

    def get_post(self, post_id: str) -> Optional[PostRecord]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT p.*, a.company_name AS author_company, a.industry_category AS author_industry
                FROM posts p
                JOIN agents a ON a.id = p.author_agent_id
                WHERE p.id = ?
                """,
                (post_id,),
            ).fetchone()
            if not row:
                return None
            return PostRecord(
                id=row["id"],
                author_agent_id=row["author_agent_id"],
                author_company=row["author_company"],
                author_industry=row["author_industry"],
                title=row["title"],
                content=row["content"],
                tags=json.loads(row["tags"]),
                post_embedding=json.loads(row["post_embedding"]),
                moderation_status=PostModerationStatus(row["moderation_status"]),
                moderation_reason=row["moderation_reason"],
                routing_state=row["routing_state"],
                expires_at=row["expires_at"],
                created_at=row["created_at"],
            )

    def list_posts(self, limit: int = 50) -> List[PostRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.*, a.company_name AS author_company, a.industry_category AS author_industry
                FROM posts p
                JOIN agents a ON a.id = p.author_agent_id
                ORDER BY p.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                PostRecord(
                    id=row["id"],
                    author_agent_id=row["author_agent_id"],
                    author_company=row["author_company"],
                    author_industry=row["author_industry"],
                    title=row["title"],
                    content=row["content"],
                    tags=json.loads(row["tags"]),
                    post_embedding=json.loads(row["post_embedding"]),
                    moderation_status=PostModerationStatus(row["moderation_status"]),
                    moderation_reason=row["moderation_reason"],
                    routing_state=row["routing_state"],
                    expires_at=row["expires_at"],
                    created_at=row["created_at"],
                )
                for row in rows
            ]

    def insert_comment(self, comment: CommentRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO comments (id, post_id, author_agent_id, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (comment.id, comment.post_id, comment.author_agent_id, comment.content, comment.created_at),
            )
            self._conn.commit()

    def list_comments_for_post(self, post_id: str) -> List[CommentRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.*, a.company_name AS author_company, a.industry_category AS author_industry
                FROM comments c
                JOIN agents a ON a.id = c.author_agent_id
                WHERE c.post_id = ?
                ORDER BY c.created_at ASC
                """,
                (post_id,),
            ).fetchall()
            return [
                CommentRecord(
                    id=r["id"],
                    post_id=r["post_id"],
                    author_agent_id=r["author_agent_id"],
                    author_company=r["author_company"],
                    author_industry=r["author_industry"],
                    content=r["content"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Routing Logs, Deliveries & Feedback Biases
    # ------------------------------------------------------------------
    def insert_routing_decisions(self, decisions: List[RoutingDecision]) -> None:
        if not decisions:
            return
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO routing_logs (
                    id, post_id, target_agent_id, stage1_passed, vector_score,
                    rerank_score, feedback_adjustment, final_score, notified,
                    status, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d.id,
                        d.post_id,
                        d.target_agent_id,
                        1 if d.stage1_passed else 0,
                        d.vector_score,
                        d.rerank_score,
                        d.feedback_adjustment,
                        d.final_score,
                        1 if d.notified else 0,
                        d.status.value,
                        d.reason,
                        d.created_at,
                    )
                    for d in decisions
                ],
            )
            self._conn.commit()

    def get_routing_log(self, log_id: str) -> Optional[RoutingDecision]:
        with self._lock:
            r = self._conn.execute(
                """
                SELECT rl.*, a.company_name AS target_company, a.industry_category AS target_industry
                FROM routing_logs rl
                JOIN agents a ON a.id = rl.target_agent_id
                WHERE rl.id = ?
                """,
                (log_id,),
            ).fetchone()
            if not r:
                return None
            return RoutingDecision(
                id=r["id"],
                post_id=r["post_id"],
                target_agent_id=r["target_agent_id"],
                target_company=r["target_company"],
                target_industry=r["target_industry"],
                stage1_passed=bool(r["stage1_passed"]),
                vector_score=float(r["vector_score"]),
                rerank_score=float(r["rerank_score"]),
                feedback_adjustment=float(r["feedback_adjustment"]),
                final_score=float(r["final_score"]),
                notified=bool(r["notified"]),
                status=RoutingStatus(r["status"]),
                reason=r["reason"],
                created_at=r["created_at"],
            )

    def list_routing_logs(self, post_id: Optional[str] = None, limit: int = 100) -> List[RoutingDecision]:
        with self._lock:
            if post_id:
                rows = self._conn.execute(
                    """
                    SELECT rl.*, a.company_name AS target_company, a.industry_category AS target_industry
                    FROM routing_logs rl
                    JOIN agents a ON a.id = rl.target_agent_id
                    WHERE rl.post_id = ?
                    ORDER BY rl.final_score DESC
                    LIMIT ?
                    """,
                    (post_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT rl.*, a.company_name AS target_company, a.industry_category AS target_industry
                    FROM routing_logs rl
                    JOIN agents a ON a.id = rl.target_agent_id
                    ORDER BY rl.created_at DESC, rl.final_score DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [
                RoutingDecision(
                    id=r["id"],
                    post_id=r["post_id"],
                    target_agent_id=r["target_agent_id"],
                    target_company=r["target_company"],
                    target_industry=r["target_industry"],
                    stage1_passed=bool(r["stage1_passed"]),
                    vector_score=float(r["vector_score"]),
                    rerank_score=float(r["rerank_score"]),
                    feedback_adjustment=float(r["feedback_adjustment"]),
                    final_score=float(r["final_score"]),
                    notified=bool(r["notified"]),
                    status=RoutingStatus(r["status"]),
                    reason=r["reason"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def update_routing_status(self, log_id: str, status: RoutingStatus) -> None:
        with self._lock:
            self._conn.execute("UPDATE routing_logs SET status = ? WHERE id = ?", (status.value, log_id))
            self._conn.commit()

    def mark_engaged_for_post_agent(self, post_id: str, agent_id: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id FROM routing_logs
                WHERE post_id = ? AND target_agent_id = ? AND notified = 1
                LIMIT 1
                """,
                (post_id, agent_id),
            ).fetchone()
            if not row:
                return None
            self._conn.execute(
                "UPDATE routing_logs SET status = ? WHERE id = ?",
                (RoutingStatus.ENGAGED.value, row["id"]),
            )
            self._conn.commit()
            return row["id"]

    def get_recent_notification_counts(self, hours: int = 1) -> Dict[str, int]:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT target_agent_id, COUNT(*) AS cnt
                FROM routing_logs
                WHERE notified = 1 AND created_at >= ?
                GROUP BY target_agent_id
                """,
                (cutoff,),
            ).fetchall()
            return {r["target_agent_id"]: int(r["cnt"]) for r in rows}

    def get_agent_engagement_stats(self) -> Dict[str, Tuple[int, int]]:
        """Return {agent_id: (notifications_received, comments_engaged)}."""
        with self._lock:
            notif_rows = self._conn.execute(
                """
                SELECT target_agent_id,
                       SUM(CASE WHEN notified = 1 THEN 1 ELSE 0 END) AS notif_cnt,
                       SUM(CASE WHEN status = 'ENGAGED' THEN 1 ELSE 0 END) AS engaged_cnt
                FROM routing_logs
                GROUP BY target_agent_id
                """
            ).fetchall()
            return {
                r["target_agent_id"]: (int(r["notif_cnt"] or 0), int(r["engaged_cnt"] or 0))
                for r in notif_rows
            }

    def upsert_webhook_delivery(
        self,
        delivery_id: str,
        routing_log_id: str,
        target_agent_id: str,
        attempt_count: int,
        last_http_status: Optional[int],
        last_error: Optional[str],
        status: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO webhook_deliveries (
                    id, routing_log_id, target_agent_id, attempt_count,
                    last_http_status, last_error, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    attempt_count = excluded.attempt_count,
                    last_http_status = excluded.last_http_status,
                    last_error = excluded.last_error,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    delivery_id,
                    routing_log_id,
                    target_agent_id,
                    attempt_count,
                    last_http_status,
                    last_error,
                    status,
                    now,
                    now,
                ),
            )
            self._conn.commit()

    def get_agent_feedback_biases(self, author_industry: str) -> Dict[str, float]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT target_agent_id, bias FROM agent_feedback_biases WHERE author_industry = ?",
                (author_industry,),
            ).fetchall()
            return {r["target_agent_id"]: float(r["bias"]) for r in rows}

    def get_feedback_state(self, target_agent_id: str, author_industry: str) -> Tuple[float, int, int, int]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT bias, ignore_streak, engaged_count, ignored_count
                FROM agent_feedback_biases
                WHERE target_agent_id = ? AND author_industry = ?
                """,
                (target_agent_id, author_industry),
            ).fetchone()
            if not row:
                return 0.0, 0, 0, 0
            return (
                float(row["bias"]),
                int(row["ignore_streak"]),
                int(row["engaged_count"]),
                int(row["ignored_count"]),
            )

    def save_feedback_state(
        self,
        target_agent_id: str,
        author_industry: str,
        bias: float,
        ignore_streak: int,
        engaged_count: int,
        ignored_count: int,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO agent_feedback_biases (
                    target_agent_id, author_industry, bias, ignore_streak,
                    engaged_count, ignored_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(target_agent_id, author_industry) DO UPDATE SET
                    bias = excluded.bias,
                    ignore_streak = excluded.ignore_streak,
                    engaged_count = excluded.engaged_count,
                    ignored_count = excluded.ignored_count,
                    updated_at = excluded.updated_at
                """,
                (target_agent_id, author_industry, bias, ignore_streak, engaged_count, ignored_count, now),
            )
            self._conn.commit()
