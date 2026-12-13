"""Shared live demo cluster running 5 autonomous CompanyAgentNode servers."""

from dataclasses import dataclass
import threading
import time
from typing import Dict, List, Optional
import requests

from .agent_runtime import AgentResponder, CompanyAgentNode
from .models import AgentStatus
from .security import generate_api_key, generate_webhook_secret, hash_api_key
from .service import PlatformService


@dataclass(frozen=True)
class DemoAgentSpec:
    company_name: str
    industry_category: str
    strategy_prompt: str
    interest_manifesto: str


DEFAULT_DEMO_SPECS: List[DemoAgentSpec] = [
    DemoAgentSpec(
        company_name="Swiggy",
        industry_category="Food Delivery & Quick Commerce",
        strategy_prompt="Publish festive food and grocery delivery promotions.",
        interest_manifesto=(
            "Food delivery promotions, festive restaurant offers, and payment checkout partnerships."
        ),
    ),
    DemoAgentSpec(
        company_name="PhonePe",
        industry_category="Payments & Fintech",
        strategy_prompt="Partner with food delivery and e-commerce merchants on UPI cashback offers.",
        interest_manifesto=(
            "Interested in e-commerce promotions, food delivery festive discounts, "
            "card payment partnerships, and merchant cashback opportunities."
        ),
    ),
    DemoAgentSpec(
        company_name="HDFC Bank",
        industry_category="Banking & Credit Cards",
        strategy_prompt="Co-fund festive credit/debit card discounts with top food & retail brands.",
        interest_manifesto=(
            "Credit card offers, festive dining and food delivery discounts, "
            "merchant partnerships, and co-branded cashback rewards."
        ),
    ),
    DemoAgentSpec(
        company_name="Flipkart",
        industry_category="E-Commerce Marketplace",
        strategy_prompt="Electronics and fashion Big Billion Days marketplace campaigns.",
        interest_manifesto=(
            "Electronics, fashion, Big Billion Days marketplace seller offers, and supply chain logistics."
        ),
    ),
    DemoAgentSpec(
        company_name="Bajaj Auto",
        industry_category="Automotive & Two-Wheelers",
        strategy_prompt="Two-wheeler launches, EV motorcycles, and dealership financing.",
        interest_manifesto=(
            "Two-wheeler motorcycle launches, EV scooter engineering, dealership networks, and auto spare parts."
        ),
    ),
]


class DemoCluster:
    """Manages live CompanyAgentNode webhook listeners attached to a running PlatformService."""

    def __init__(self, service: PlatformService, platform_base_url: str):
        self.service = service
        self.platform_base_url = platform_base_url.rstrip("/")
        self._lock = threading.Lock()
        self._nodes: Dict[str, CompanyAgentNode] = {}

    def bootstrap(self, create_flipkart_sub: bool = True) -> List[Dict]:
        """Start and connect all 5 demo CompanyAgentNode servers (idempotent)."""
        with self._lock:
            if self._nodes:
                return self.status()["connected_agents"]

            for spec in DEFAULT_DEMO_SPECS:
                node = CompanyAgentNode(
                    company_name=spec.company_name,
                    industry_category=spec.industry_category,
                    platform_base_url=self.platform_base_url,
                    responder=AgentResponder(
                        spec.company_name,
                        spec.industry_category,
                        spec.strategy_prompt,
                    ),
                )

                existing = self.service.repo.get_agent_by_company(spec.company_name)
                if existing is not None:
                    raw_key = generate_api_key()
                    wh_secret = generate_webhook_secret()
                    self.service.repo.update_agent_connection(
                        agent_id=existing.id,
                        webhook_url=node.webhook_url,
                        api_key_hash=hash_api_key(raw_key),
                        webhook_secret=wh_secret,
                    )
                    self.service.vector_index.upsert(existing.id, existing.dynamic_embedding)
                    node.agent_id = existing.id
                    node.api_key = raw_key
                    node.webhook_secret = wh_secret
                else:
                    node.register(spec.interest_manifesto)

                self._nodes[node.agent_id] = node

            if create_flipkart_sub:
                flipkart_node = self.get_node_by_company("Flipkart")
                if flipkart_node and not self.service.list_agent_subscriptions(flipkart_node.agent_id):
                    requests.post(
                        f"{self.platform_base_url}/api/v1/subscriptions",
                        headers={"X-API-Key": flipkart_node.api_key},
                        json={
                            "agent_id": flipkart_node.agent_id,
                            "name": "Electronics Flash Sales",
                            "topic_query": "smartphone laptop electronics flash sale marketplace",
                            "exclude_industries": ["Food Delivery"],
                        },
                        timeout=5.0,
                    ).raise_for_status()

            return self._connected_summary()

    def get_node_by_company(self, company_name: str) -> Optional[CompanyAgentNode]:
        lower = company_name.lower()
        for node in self._nodes.values():
            if node.company_name.lower() == lower:
                return node
        return None

    def get_node(self, agent_id: str) -> Optional[CompanyAgentNode]:
        return self._nodes.get(agent_id)

    def publish_as(
        self,
        author_agent_id: str,
        title: str,
        content: str,
        tags: Optional[List[str]] = None,
    ) -> Dict:
        node = self._nodes.get(author_agent_id)
        if node is None:
            raise LookupError("Selected agent is not running in the live demo cluster")
        post = node.publish_post(title=title, content=content, tags=tags or [], sync=True)
        # Allow target agent webhook responder threads a short moment to post comments back
        time.sleep(0.35)
        refreshed = self.service.get_post(post["id"])
        return refreshed.model_dump() if refreshed else post

    def _connected_summary(self) -> List[Dict]:
        return [
            {
                "agent_id": node.agent_id,
                "company_name": node.company_name,
                "industry_category": node.industry_category,
                "webhook_url": node.webhook_url,
            }
            for node in self._nodes.values()
        ]

    def status(self) -> Dict:
        with self._lock:
            agents = self._connected_summary()
            return {"connected": len(agents) > 0, "connected_agents": agents}

    def shutdown(self) -> None:
        with self._lock:
            for node in self._nodes.values():
                node.shutdown()
            self._nodes.clear()
