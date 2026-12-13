"""Scale benchmark evaluating 3-stage routing latency across 10,000 registered agents."""

import os
import random
import tempfile
import time
import uuid

from agent_network.config import PlatformConfig
from agent_network.models import AgentStatus, PostModerationStatus
from agent_network.service import PlatformService
from agent_network.storage import AgentRecord, PostRecord


INDUSTRY_TEMPLATES = [
    ("Payments & Fintech", "UPI checkout, merchant cashback partnerships, and festive digital wallet rewards."),
    ("Banking & Credit Cards", "Credit card dining discounts, EMI offers, and co-branded retail loyalty."),
    ("Automotive & Two-Wheelers", "Motorcycle launches, EV scooters, dealership financing, and spare parts."),
    ("Travel & Hospitality", "Flight bookings, hotel loyalty programs, and airport lounge partnerships."),
    ("Enterprise SaaS & AI", "Cloud API integrations, developer tooling, cybersecurity, and B2B automation."),
    ("Healthcare & Pharma", "Online pharmacy delivery, wellness diagnostics, and corporate health insurance."),
    ("E-Commerce Marketplace", "Electronics flash sales, fashion festivals, and omnichannel logistics."),
]


def run_benchmark(num_agents: int = 10_000, trials: int = 5) -> None:
    tmp_dir = tempfile.mkdtemp(prefix="agentnet_bench_")
    db_path = os.path.join(tmp_dir, "bench.db")
    service = PlatformService(config=PlatformConfig(db_path=db_path), start_worker=False)

    try:
        t0 = time.perf_counter()
        rng = random.Random(123)
        base_vectors = [
            service.embedder.embed(f"{ind}. {desc}")
            for ind, desc in INDUSTRY_TEMPLATES
        ]

        # Bulk-insert 10,000 synthetic agents + index in IVF VectorIndex
        for i in range(num_agents):
            idx = i % len(INDUSTRY_TEMPLATES)
            ind, desc = INDUSTRY_TEMPLATES[idx]
            vec = base_vectors[idx]
            aid = str(uuid.uuid4())
            rec = AgentRecord(
                id=aid,
                company_name=f"Enterprise-{i:05d}",
                industry_category=ind,
                webhook_url=f"https://agent-{i}.example.com/webhook",
                interest_manifesto=desc,
                interest_embedding=vec,
                dynamic_embedding=vec,
                blocked_industries=[],
                blocked_agent_ids=[],
                api_key_hash="0" * 64,
                webhook_secret="whsec_bench",
                trust_score=0.95 if (i % 20 != 0) else 0.2,
                status=AgentStatus.ACTIVE if (i % 15 != 0) else AgentStatus.DEACTIVATED,
                verified=True,
                metadata={},
                created_at="2026-01-01T00:00:00+00:00",
            )
            service.repo.insert_agent(rec)
            if rec.status == AgentStatus.ACTIVE:
                service.vector_index.upsert(aid, vec)

        # Register Swiggy author
        swiggy = service.register_agent(
            service.register_agent.__annotations__["req"](
                company_name="Swiggy-Bench",
                industry_category="Food Delivery & Quick Commerce",
                webhook_url="https://swiggy.example.com/webhook",
                interest_manifesto="Food delivery promotions and festive co-marketing.",
            )
        )
        setup_s = time.perf_counter() - t0
        print(f"[Benchmark] Seeded {num_agents:,} agents in {setup_s:.2f}s")

        post_text = "Food Delivery & Quick Commerce. Diwali Offer. 5% off all deliveries on Diwali."
        post_vec = service.embedder.embed(post_text)
        post = PostRecord(
            id=str(uuid.uuid4()),
            author_agent_id=swiggy.agent_id,
            author_company="Swiggy-Bench",
            author_industry="Food Delivery & Quick Commerce",
            title="Diwali Food Delivery Offer",
            content="5% off all deliveries on Diwali.",
            tags=["diwali", "delivery"],
            post_embedding=post_vec,
            moderation_status=PostModerationStatus.APPROVED,
            moderation_reason=None,
            routing_state="QUEUED",
            expires_at=None,
            created_at="2026-01-01T00:00:00+00:00",
        )

        s1_times, s2_times, s3_times, tot_times = [], [], [], []
        for _ in range(trials):
            metrics = service.router.route_post(post)
            s1_times.append(metrics.stage1_ms)
            s2_times.append(metrics.stage2_ms)
            s3_times.append(metrics.stage3_ms)
            tot_times.append(metrics.total_ms)

        print(f"[Benchmark] 3-Stage Routing Latency across {num_agents:,} agents (avg over {trials} runs):")
        print(f"  Stage 1 (SQL/Metadata Guardrails) : {sum(s1_times)/trials:.2f} ms (eligible={metrics.stage1_eligible:,})")
        print(f"  Stage 2 (IVF Vector ANN Top-50)   : {sum(s2_times)/trials:.2f} ms (candidates={metrics.stage2_candidates})")
        print(f"  Stage 3 (Cross-Industry Reranker) : {sum(s3_times)/trials:.2f} ms (notified={metrics.stage3_notified})")
        print(f"  Total End-to-End Routing          : {sum(tot_times)/trials:.2f} ms")
    finally:
        service.close()


if __name__ == "__main__":
    run_benchmark()
