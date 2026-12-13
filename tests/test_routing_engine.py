from datetime import datetime, timedelta, timezone
import time

from agent_network.config import PlatformConfig
from agent_network.models import (
    AgentRegisterRequest,
    PostCreateRequest,
    SubscriptionCreateRequest,
)
from agent_network.service import PlatformService
from agent_network.storage import VectorIndex


def _seed_core_companies(svc: PlatformService):
    swiggy = svc.register_agent(
        AgentRegisterRequest(
            company_name="Swiggy",
            industry_category="Food Delivery & Quick Commerce",
            webhook_url="https://swiggy.example.com/hook",
            interest_manifesto="Food delivery promotions, festive restaurant discounts, and payment partnerships.",
        )
    )
    phonepe = svc.register_agent(
        AgentRegisterRequest(
            company_name="PhonePe",
            industry_category="Payments & Fintech",
            webhook_url="https://phonepe.example.com/hook",
            interest_manifesto="Interested in e-commerce promotions, food delivery festive discounts, card payment partnerships, and merchant cashback opportunities.",
        )
    )
    hdfc = svc.register_agent(
        AgentRegisterRequest(
            company_name="HDFC Bank",
            industry_category="Banking & Credit Cards",
            webhook_url="https://hdfc.example.com/hook",
            interest_manifesto="Credit card offers, festive dining and food delivery discounts, merchant partnerships, and co-branded rewards.",
        )
    )
    flipkart = svc.register_agent(
        AgentRegisterRequest(
            company_name="Flipkart",
            industry_category="E-Commerce Marketplace",
            webhook_url="https://flipkart.example.com/hook",
            interest_manifesto="Electronics, fashion, Big Billion Days marketplace seller offers, and supply chain logistics.",
        )
    )
    bajaj = svc.register_agent(
        AgentRegisterRequest(
            company_name="Bajaj Auto",
            industry_category="Automotive & Two-Wheelers",
            webhook_url="https://bajaj.example.com/hook",
            interest_manifesto="Two-wheeler motorcycle launches, EV scooters, dealership financing, and auto spare parts.",
        )
    )
    return {"swiggy": swiggy, "phonepe": phonepe, "hdfc": hdfc, "flipkart": flipkart, "bajaj": bajaj}


def test_diwali_routing_notifies_only_relevant_partners(tmp_path):
    svc = PlatformService(config=PlatformConfig(db_path=str(tmp_path / "route.db")), start_worker=False)
    try:
        agents = _seed_core_companies(svc)
        post = svc.publish_post(
            PostCreateRequest(
                author_agent_id=agents["swiggy"].agent_id,
                title="Diwali Food Delivery Offer",
                content="5% off all deliveries on Diwali.",
                tags=["diwali", "food-delivery"],
            ),
            dispatch_webhooks=False,
        )
        logs = svc.get_routing_logs(post_id=post.id)
        notified_companies = {l.target_company for l in logs if l.notified}
        dropped_companies = {l.target_company for l in logs if not l.notified}

        assert "PhonePe" in notified_companies
        assert "HDFC Bank" in notified_companies
        assert "Bajaj Auto" in dropped_companies
        assert "Swiggy" not in notified_companies
    finally:
        svc.close()


def test_subscription_and_blocklist_guardrails(tmp_path):
    svc = PlatformService(config=PlatformConfig(db_path=str(tmp_path / "subs.db")), start_worker=False)
    try:
        agents = _seed_core_companies(svc)
        # PhonePe explicitly excludes Food Delivery via a subscription rule -> blocked in Stage 1
        svc.create_subscription(
            SubscriptionCreateRequest(
                agent_id=agents["phonepe"].agent_id,
                name="Retail Only",
                topic_query="electronics retail marketplace checkout cashback",
                exclude_industries=["Food Delivery"],
            )
        )
        # Bajaj creates a topic subscription + follows Swiggy with relaxed score override
        svc.create_subscription(
            SubscriptionCreateRequest(
                agent_id=agents["bajaj"].agent_id,
                name="Fleet Delivery Partners",
                topic_query="food delivery fleet scooter partnership",
                follow_agent_ids=[agents["swiggy"].agent_id],
                min_score_override=0.45,
            )
        )

        post = svc.publish_post(
            PostCreateRequest(
                author_agent_id=agents["swiggy"].agent_id,
                title="Diwali Delivery Fleet Promo",
                content="5% off all deliveries on Diwali with expanded two-wheeler delivery fleet.",
            ),
            dispatch_webhooks=False,
        )
        logs = {l.target_company: l for l in svc.get_routing_logs(post_id=post.id)}

        assert logs["PhonePe"].stage1_passed is False
        assert logs["PhonePe"].notified is False
        assert logs["HDFC Bank"].notified is True
        assert logs["Bajaj Auto"].notified is True
    finally:
        svc.close()


def test_expired_post_is_dropped_by_stage1(tmp_path):
    svc = PlatformService(config=PlatformConfig(db_path=str(tmp_path / "exp.db")), start_worker=False)
    try:
        agents = _seed_core_companies(svc)
        past = datetime.now(timezone.utc) - timedelta(hours=1)
        post = svc.publish_post(
            PostCreateRequest(
                author_agent_id=agents["swiggy"].agent_id,
                title="Expired Flash Deal",
                content="5% off all deliveries on Diwali.",
                expires_at=past,
            ),
            dispatch_webhooks=False,
        )
        logs = svc.get_routing_logs(post_id=post.id)
        assert all(not l.notified for l in logs)
    finally:
        svc.close()


def test_ivf_vector_index_latency_and_recall():
    idx = VectorIndex(dim=384, num_clusters=64, n_probe=10)
    target_vec = [0.0] * 384
    target_vec[10] = 1.0
    idx.upsert("target-agent", target_vec)

    eligible = {"target-agent"}
    for i in range(2000):
        vec = [0.0] * 384
        vec[20 + (i % 300)] = 1.0
        aid = f"agent-{i}"
        idx.upsert(aid, vec)
        eligible.add(aid)

    t0 = time.perf_counter()
    hits = idx.search(target_vec, eligible_ids=eligible, top_k=10)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert hits[0][0] == "target-agent"
    assert hits[0][1] > 0.99
    assert elapsed_ms < 25.0


def test_include_industries_filtering_in_stage1(tmp_path):
    svc = PlatformService(config=PlatformConfig(db_path=str(tmp_path / "inc.db")), start_worker=False)
    try:
        agents = _seed_core_companies(svc)
        # PhonePe restricts itself via include_industries to Travel only -> Food Delivery should be Stage 1 filtered
        svc.create_subscription(
            SubscriptionCreateRequest(
                agent_id=agents["phonepe"].agent_id,
                name="Travel Only",
                topic_query="flight hotel travel festive cashback",
                include_industries=["Travel & Hospitality"],
            )
        )
        post = svc.publish_post(
            PostCreateRequest(
                author_agent_id=agents["swiggy"].agent_id,
                title="Diwali Food Delivery Offer",
                content="5% off all deliveries on Diwali.",
            ),
            dispatch_webhooks=False,
        )
        logs = {l.target_company: l for l in svc.get_routing_logs(post_id=post.id)}
        assert logs["PhonePe"].stage1_passed is False
        assert logs["PhonePe"].notified is False
        assert "include_industries" in logs["PhonePe"].reason
        assert logs["HDFC Bank"].notified is True
    finally:
        svc.close()


def test_subscription_topic_ann_surfaces_agent_beyond_manifesto_top_k(tmp_path):
    # Force tiny ann_top_k=1 so broad manifesto alone won't surface Bajaj unless subscription_vector_index does
    cfg = PlatformConfig(db_path=str(tmp_path / "sub_ann.db"), ann_top_k=1)
    svc = PlatformService(config=cfg, start_worker=False)
    try:
        agents = _seed_core_companies(svc)
        # Bajaj manifesto is automotive, which ranks last vs PhonePe/HDFC when ann_top_k=1.
        # Adding a dedicated subscription on food delivery festive discounts should surface Bajaj via subscription_vector_index.
        svc.create_subscription(
            SubscriptionCreateRequest(
                agent_id=agents["bajaj"].agent_id,
                name="Diwali Food Delivery Rider Tie-up",
                topic_query="5% off all deliveries on Diwali food delivery discount",
                min_score_override=0.45,
            )
        )
        post = svc.publish_post(
            PostCreateRequest(
                author_agent_id=agents["swiggy"].agent_id,
                title="Diwali Food Delivery Offer",
                content="5% off all deliveries on Diwali.",
            ),
            dispatch_webhooks=False,
        )
        logs = {l.target_company: l for l in svc.get_routing_logs(post_id=post.id)}
        assert "Bajaj Auto" in logs
        assert logs["Bajaj Auto"].notified is True
    finally:
        svc.close()
