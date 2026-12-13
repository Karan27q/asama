"""Isolated Webhook Dispatcher with HMAC-SHA256 signing, retries, and circuit breakers."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import threading
import time
from typing import Callable, Dict, Optional
import uuid
import requests

from .config import PlatformConfig
from .models import RoutingStatus, WebhookNotificationEnvelope
from .security import sign_webhook_payload
from .storage import AgentRecord, PostRecord, SQLiteRepository


@dataclass
class CircuitState:
    consecutive_failures: int = 0
    open_until: float = 0.0


class CircuitBreakerRegistry:
    """Per-agent circuit breaker so slow/down recipient servers never stall queues."""

    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 30.0):
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self._states: Dict[str, CircuitState] = {}

    def is_open(self, agent_id: str, now: Optional[float] = None) -> bool:
        current = now if now is not None else time.monotonic()
        with self._lock:
            state = self._states.get(agent_id)
            if not state:
                return False
            if state.open_until > current:
                return True
            if state.open_until > 0.0 and current >= state.open_until:
                # Half-open reset after cooldown
                state.open_until = 0.0
                state.consecutive_failures = max(0, self.failure_threshold - 1)
            return False

    def record_success(self, agent_id: str) -> None:
        with self._lock:
            self._states[agent_id] = CircuitState(consecutive_failures=0, open_until=0.0)

    def record_failure(self, agent_id: str, now: Optional[float] = None) -> bool:
        """Record delivery failure; returns True if circuit just tripped open."""
        current = now if now is not None else time.monotonic()
        with self._lock:
            state = self._states.setdefault(agent_id, CircuitState())
            state.consecutive_failures += 1
            if state.consecutive_failures >= self.failure_threshold:
                state.open_until = current + self.cooldown_seconds
                return True
            return False

    def get_status(self, agent_id: str) -> Dict:
        now = time.monotonic()
        with self._lock:
            state = self._states.get(agent_id)
            if not state:
                return {"open": False, "consecutive_failures": 0}
            return {
                "open": state.open_until > now,
                "consecutive_failures": state.consecutive_failures,
            }


class WebhookDispatcher:
    """Dispatches signed notification payloads inside an isolated worker pool."""

    def __init__(
        self,
        repo: SQLiteRepository,
        config: PlatformConfig,
        http_post: Optional[Callable[..., requests.Response]] = None,
    ):
        self.repo = repo
        self.config = config
        self._http_post = http_post or requests.post
        self.circuits = CircuitBreakerRegistry(
            failure_threshold=config.circuit_breaker_failure_threshold,
            cooldown_seconds=config.circuit_breaker_cooldown_seconds,
        )
        self._executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="webhook-worker")

    def dispatch_async(
        self,
        routing_log_id: str,
        target_agent: AgentRecord,
        post: PostRecord,
        final_score: float,
        reason: str,
    ):
        """Queue webhook delivery onto the isolated thread pool and return Future."""
        return self._executor.submit(
            self.deliver_sync,
            routing_log_id,
            target_agent,
            post,
            final_score,
            reason,
        )

    def deliver_sync(
        self,
        routing_log_id: str,
        target_agent: AgentRecord,
        post: PostRecord,
        final_score: float,
        reason: str,
    ) -> bool:
        delivery_id = str(uuid.uuid4())

        if self.circuits.is_open(target_agent.id):
            self.repo.upsert_webhook_delivery(
                delivery_id=delivery_id,
                routing_log_id=routing_log_id,
                target_agent_id=target_agent.id,
                attempt_count=0,
                last_http_status=None,
                last_error="Circuit breaker OPEN for target agent",
                status="CIRCUIT_OPEN",
            )
            self.repo.update_routing_status(routing_log_id, RoutingStatus.FAILED)
            return False

        envelope = WebhookNotificationEnvelope(
            delivery_id=delivery_id,
            routing_log_id=routing_log_id,
            issued_at=datetime.now(timezone.utc).isoformat(),
            relevance={"final_score": final_score, "reason": reason},
            post_data={
                "post_id": post.id,
                "author_agent_id": post.author_agent_id,
                "author_company": post.author_company,
                "author_industry": post.author_industry,
                "title": post.title,
                "content": post.content,
                "tags": post.tags,
                "created_at": post.created_at,
            },
        )
        body_bytes = json.dumps(envelope.model_dump(), separators=(",", ":")).encode("utf-8")

        last_status: Optional[int] = None
        last_error: Optional[str] = None

        for attempt in range(1, self.config.webhook_max_retries + 1):
            ts = str(int(time.time()))
            sig = sign_webhook_payload(target_agent.webhook_secret, ts, body_bytes)
            headers = {
                "Content-Type": "application/json",
                "X-AgentNet-Event": "post.relevant",
                "X-AgentNet-Delivery": delivery_id,
                "X-AgentNet-Timestamp": ts,
                "X-AgentNet-Signature": sig,
            }
            try:
                resp = self._http_post(
                    target_agent.webhook_url,
                    data=body_bytes,
                    headers=headers,
                    timeout=self.config.webhook_timeout_seconds,
                )
                last_status = resp.status_code
                if 200 <= resp.status_code < 300:
                    self.circuits.record_success(target_agent.id)
                    self.repo.upsert_webhook_delivery(
                        delivery_id=delivery_id,
                        routing_log_id=routing_log_id,
                        target_agent_id=target_agent.id,
                        attempt_count=attempt,
                        last_http_status=last_status,
                        last_error=None,
                        status="DELIVERED",
                    )
                    self.repo.update_routing_status(routing_log_id, RoutingStatus.DELIVERED)
                    return True
                last_error = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_error = str(exc)

            if attempt < self.config.webhook_max_retries:
                time.sleep(self.config.webhook_backoff_base_seconds * (2 ** (attempt - 1)))

        self.circuits.record_failure(target_agent.id)
        self.repo.upsert_webhook_delivery(
            delivery_id=delivery_id,
            routing_log_id=routing_log_id,
            target_agent_id=target_agent.id,
            attempt_count=self.config.webhook_max_retries,
            last_http_status=last_status,
            last_error=last_error,
            status="FAILED",
        )
        self.repo.update_routing_status(routing_log_id, RoutingStatus.FAILED)
        return False

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)
