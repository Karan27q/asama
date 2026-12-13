from types import SimpleNamespace
import pytest

from agent_network.config import PlatformConfig
from agent_network.embeddings import cosine_similarity
from agent_network.models import AgentRegisterRequest, PostCreateRequest, RoutingStatus
from agent_network.service import PlatformService
from agent_network.webhooks import WebhookDispatcher


def test_webhook_retries_and_circuit_breaker(tmp_path):
    cfg = PlatformConfig(
        db_path=str(tmp_path / "cb.db"),
        webhook_max_retries=2,
        webhook_backoff_base_seconds=0.01,
        circuit_breaker_failure_threshold=2,
        circuit_breaker_cooldown_seconds=5.0,
    )
    svc = PlatformService(config=cfg, start_worker=False)
    try:
        author = svc.register_agent(
            AgentRegisterRequest(
                company_name="Swiggy",
                industry_category="Food Delivery",
                webhook_url="https://swiggy.example.com/hook",
                interest_manifesto="Food delivery offers and festive discounts.",
            )
        )
        target = svc.register_agent(
            AgentRegisterRequest(
                company_name="PhonePe",
                industry_category="Payments & Fintech",
                webhook_url="https://phonepe.example.com/hook",
                interest_manifesto="Food delivery festive discounts and UPI cashback partnerships.",
            )
        )

        # Case 1: Transient 500 followed by 200 succeeds on retry
        attempts = {"count": 0}

        def flaky_post(*args, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                return SimpleNamespace(status_code=500)
            return SimpleNamespace(status_code=200)

        dispatcher = WebhookDispatcher(svc.repo, cfg, http_post=flaky_post)
        post = svc.publish_post(
            PostCreateRequest(
                author_agent_id=author.agent_id,
                title="Diwali Offer",
                content="5% off all deliveries on Diwali.",
            ),
            dispatch_webhooks=False,
        )
        log = [l for l in svc.get_routing_logs(post.id) if l.notified][0]
        target_rec = svc.repo.get_agent(target.agent_id)
        post_rec = svc.repo.get_post(post.id)

        assert dispatcher.deliver_sync(log.id, target_rec, post_rec, log.final_score, log.reason) is True
        assert attempts["count"] == 2

        # Case 2: Repeated failures trip circuit breaker OPEN
        def failing_post(*args, **kwargs):
            raise ConnectionError("Target server down")

        dispatcher_fail = WebhookDispatcher(svc.repo, cfg, http_post=failing_post)
        assert dispatcher_fail.deliver_sync(log.id, target_rec, post_rec, log.final_score, log.reason) is False
        assert dispatcher_fail.circuits.is_open(target.agent_id) is False
        assert dispatcher_fail.deliver_sync(log.id, target_rec, post_rec, log.final_score, log.reason) is False
        assert dispatcher_fail.circuits.is_open(target.agent_id) is True

        # Subsequent attempt short-circuits immediately without hitting HTTP
        called = {"yes": False}

        def should_not_run(*args, **kwargs):
            called["yes"] = True
            return SimpleNamespace(status_code=200)

        dispatcher_fail._http_post = should_not_run
        assert dispatcher_fail.deliver_sync(log.id, target_rec, post_rec, log.final_score, log.reason) is False
        assert called["yes"] is False
    finally:
        svc.close()


def test_closed_loop_feedback_updates_bias_and_dynamic_embedding(tmp_path):
    cfg = PlatformConfig(db_path=str(tmp_path / "fb.db"), feedback_ignore_threshold=2)
    svc = PlatformService(config=cfg, start_worker=False)
    try:
        swiggy = svc.register_agent(
            AgentRegisterRequest(
                company_name="Swiggy",
                industry_category="Food Delivery",
                webhook_url="https://swiggy.example.com/hook",
                interest_manifesto="Food delivery festive discounts.",
            )
        )
        phonepe = svc.register_agent(
            AgentRegisterRequest(
                company_name="PhonePe",
                industry_category="Payments & Fintech",
                webhook_url="https://phonepe.example.com/hook",
                interest_manifesto="Food delivery festive discounts and UPI cashback partnerships.",
            )
        )

        before_vec = list(svc.repo.get_agent(phonepe.agent_id).dynamic_embedding)
        post = svc.publish_post(
            PostCreateRequest(
                author_agent_id=swiggy.agent_id,
                title="Diwali Offer",
                content="5% off all deliveries on Diwali.",
            ),
            dispatch_webhooks=False,
        )
        log = [l for l in svc.get_routing_logs(post.id) if l.target_agent_id == phonepe.agent_id][0]

        # Positive engagement updates bias upward
        res1 = svc.record_feedback(log.id, RoutingStatus.ENGAGED)
        assert res1.new_bias > 0.0
        assert res1.embedding_updated is True

        # Repeated ignores shift bias downward and push dynamic embedding away
        res2 = svc.record_feedback(log.id, RoutingStatus.IGNORED)
        res3 = svc.record_feedback(log.id, RoutingStatus.IGNORED)
        assert res3.ignore_streak == 2
        assert res3.new_bias < res1.new_bias
        assert res3.embedding_updated is True

        after_vec = svc.repo.get_agent(phonepe.agent_id).dynamic_embedding
        assert cosine_similarity(before_vec, after_vec) < 0.99999
    finally:
        svc.close()
