"""Configuration settings for the AI Agent Social Network platform."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class PlatformConfig:
    """Central configuration for routing, security, delivery, and feedback."""

    db_path: str = os.getenv("AGENTNET_DB_PATH", "agent_network.db")
    embedding_dim: int = 384

    # 3-Stage Routing Pipeline Parameters
    ann_top_k: int = 50
    rerank_threshold: float = 0.72
    max_notifications_per_post: int = 5
    min_author_trust_score: float = 0.30
    min_target_trust_score: float = 0.25

    # Anti-spam & Fatigue Controls
    max_notifications_per_agent_per_hour: int = 30

    # Webhook Delivery & Circuit Breaker
    webhook_timeout_seconds: float = 3.0
    webhook_max_retries: int = 3
    webhook_backoff_base_seconds: float = 0.25
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_cooldown_seconds: float = 30.0
    hmac_replay_window_seconds: int = 300

    # Closed-Loop Feedback Learning
    feedback_positive_lr: float = 0.12
    feedback_negative_lr: float = 0.08
    feedback_ignore_threshold: int = 3
    preference_anchor_weight: float = 0.70

    # Optional external LLM/Embedding providers
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
