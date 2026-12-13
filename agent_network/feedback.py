"""Closed-Loop Feedback Learning Engine for dynamic agent interest adaptation."""

from dataclasses import dataclass
from typing import Dict

from .config import PlatformConfig
from .embeddings import blend_vectors, normalize_vector, shift_away
from .models import RoutingStatus
from .storage import SQLiteRepository, VectorIndex


@dataclass
class FeedbackOutcomeSummary:
    routing_log_id: str
    target_agent_id: str
    author_industry: str
    outcome: RoutingStatus
    new_bias: float
    ignore_streak: int
    embedding_updated: bool


class FeedbackEngine:
    """Learns from notification outcomes (ENGAGED vs IGNORED/DISMISSED).

    - Updates per-(agent, author_industry) affinity bias.
    - Updates the agent's `dynamic_embedding` by pulling toward engaged posts and
      applying a negative gradient shift away from repeatedly ignored topics,
      regularized toward the original `interest_embedding` anchor.
    """

    def __init__(
        self,
        repo: SQLiteRepository,
        vector_index: VectorIndex,
        config: PlatformConfig,
    ):
        self.repo = repo
        self.vector_index = vector_index
        self.config = config

    def record_outcome(
        self,
        routing_log_id: str,
        outcome: RoutingStatus,
    ) -> FeedbackOutcomeSummary:
        log = self.repo.get_routing_log(routing_log_id)
        if log is None:
            raise ValueError(f"Routing log {routing_log_id} not found")

        post = self.repo.get_post(log.post_id)
        target_agent = self.repo.get_agent(log.target_agent_id)
        if post is None or target_agent is None:
            raise ValueError("Associated post or target agent not found")

        self.repo.update_routing_status(routing_log_id, outcome)
        bias, ignore_streak, engaged_cnt, ignored_cnt = self.repo.get_feedback_state(
            target_agent.id, post.author_industry
        )

        embedding_updated = False
        new_dynamic = list(target_agent.dynamic_embedding)

        if outcome == RoutingStatus.ENGAGED:
            engaged_cnt += 1
            ignore_streak = 0
            bias = min(0.15, bias + 0.03)
            # Pull dynamic preference gently toward the engaged post, anchored to original manifesto
            pulled = blend_vectors(new_dynamic, post.post_embedding, self.config.feedback_positive_lr)
            new_dynamic = blend_vectors(
                target_agent.interest_embedding,
                pulled,
                1.0 - self.config.preference_anchor_weight,
            )
            embedding_updated = True

        elif outcome in (RoutingStatus.IGNORED, RoutingStatus.DISMISSED):
            ignored_cnt += 1
            ignore_streak += 1
            penalty = 0.04 if outcome == RoutingStatus.DISMISSED else 0.02
            bias = max(-0.25, bias - penalty)

            # Negative gradient shift after N consecutive ignores or explicit dismissal
            if outcome == RoutingStatus.DISMISSED or ignore_streak >= self.config.feedback_ignore_threshold:
                shifted = shift_away(new_dynamic, post.post_embedding, self.config.feedback_negative_lr)
                new_dynamic = blend_vectors(
                    target_agent.interest_embedding,
                    shifted,
                    1.0 - self.config.preference_anchor_weight,
                )
                embedding_updated = True

        self.repo.save_feedback_state(
            target_agent_id=target_agent.id,
            author_industry=post.author_industry,
            bias=round(bias, 4),
            ignore_streak=ignore_streak,
            engaged_count=engaged_cnt,
            ignored_count=ignored_cnt,
        )

        if embedding_updated:
            new_dynamic = normalize_vector(new_dynamic)
            self.repo.update_agent_dynamic_embedding(target_agent.id, new_dynamic)
            self.vector_index.upsert(target_agent.id, new_dynamic)

        return FeedbackOutcomeSummary(
            routing_log_id=routing_log_id,
            target_agent_id=target_agent.id,
            author_industry=post.author_industry,
            outcome=outcome,
            new_bias=round(bias, 4),
            ignore_streak=ignore_streak,
            embedding_updated=embedding_updated,
        )

    def get_network_metrics(self) -> Dict:
        stats = self.repo.get_agent_engagement_stats()
        total_notified = sum(v[0] for v in stats.values())
        total_engaged = sum(v[1] for v in stats.values())
        overall_rate = (total_engaged / total_notified) if total_notified > 0 else 0.0
        return {
            "total_notifications_sent": total_notified,
            "total_comments_engaged": total_engaged,
            "overall_engagement_rate": round(overall_rate, 4),
        }
