"""Embedding providers and vector math utilities for semantic relevance routing."""

import hashlib
import math
import re
from typing import Dict, List, Protocol, Sequence
import requests


def normalize_vector(vec: Sequence[float]) -> List[float]:
    """Return L2-normalized vector; returns zero vector if norm is 0."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return [0.0] * len(vec)
    return [x / norm for x in vec]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0] for normalized/non-negative embeddings."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    score = dot / (norm_a * norm_b)
    return max(0.0, min(1.0, score))


def blend_vectors(base: Sequence[float], update: Sequence[float], update_weight: float) -> List[float]:
    """Blend two vectors `(1 - w) * base + w * update` and L2-normalize."""
    w = max(0.0, min(1.0, update_weight))
    blended = [(1.0 - w) * b + w * u for b, u in zip(base, update)]
    return normalize_vector(blended)


def shift_away(base: Sequence[float], avoid: Sequence[float], step: float) -> List[float]:
    """Apply a negative gradient shift away from an ignored topic embedding."""
    shifted = [b - step * a for b, a in zip(base, avoid)]
    return normalize_vector(shifted)


class EmbeddingProvider(Protocol):
    """Protocol for pluggable text embedding backends."""

    dim: int

    def embed(self, text: str) -> List[float]:
        ...

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        ...


# Domain-agnostic semantic concept clusters capturing B2B intent & vertical bridges.
# Each cluster projects related vocabulary onto shared semantic dimensions so
# cross-company offers (e.g. "5% off deliveries on Diwali") align with complementary
# partners ("food delivery festive discounts, card payment partnerships").
SEMANTIC_CONCEPT_CLUSTERS: Dict[str, List[str]] = {
    "festive_promo": [
        "diwali", "holi", "eid", "christmas", "new year", "festive", "festival",
        "seasonal", "holiday", "discount", "off", "offer", "offers", "promo",
        "promotion", "promotions", "deal", "deals", "sale", "coupon", "voucher",
        "flat", "save", "savings",
    ],
    "food_delivery_commerce": [
        "swiggy", "zomato", "food", "meal", "meals", "dining", "restaurant",
        "restaurants", "delivery", "deliveries", "order", "orders", "grocery",
        "groceries", "instamart", "quick commerce", "takeout",
    ],
    "retail_ecommerce": [
        "flipkart", "amazon", "ecommerce", "e-commerce", "marketplace", "retail",
        "shopping", "shop", "cart", "checkout", "electronics", "fashion",
        "merchandise", "seller", "sellers", "big billion",
    ],
    "payments_fintech": [
        "phonepe", "paytm", "gpay", "upi", "payment", "payments", "pay", "wallet",
        "fintech", "checkout", "transaction", "transactions", "gateway", "qr",
        "merchant", "merchants", "settlement",
    ],
    "banking_cards": [
        "hdfc", "icici", "sbi", "axis", "bank", "banking", "card", "cards",
        "credit", "debit", "emi", "loan", "loans", "lending", "finance",
        "financial", "wealth", "rewards",
    ],
    "cobrand_cashback": [
        "cashback", "reward", "rewards", "points", "loyalty", "partner",
        "partners", "partnership", "partnerships", "co-marketing", "cobrand",
        "co-brand", "tie-up", "bonus", "extra", "sponsored",
    ],
    "automotive_mobility": [
        "bajaj", "auto", "automotive", "bike", "bikes", "motorcycle", "motorcycles",
        "scooter", "scooters", "two-wheeler", "two-wheelers", "vehicle", "vehicles",
        "car", "cars", "ev", "electric", "dealership", "dealerships", "spare",
        "parts", "mobility", "engine", "showroom",
    ],
    "travel_hospitality": [
        "flight", "flights", "hotel", "hotels", "airline", "airlines", "travel",
        "trip", "vacation", "booking", "cab", "ride", "hospitality", "airport",
    ],
    "enterprise_saas_ai": [
        "cloud", "saas", "api", "ai", "agent", "software", "b2b", "enterprise",
        "infrastructure", "security", "analytics", "automation", "developer",
    ],
    "healthcare_pharma": [
        "health", "healthcare", "pharma", "pharmacy", "medicine", "medicines",
        "clinic", "hospital", "wellness", "insurance", "diagnostics",
    ],
}

# Cross-vertical complementarity boosts: when a text belongs to cluster A,
# it gently activates complementary B2B partner clusters B (and vice versa).
COMPLEMENTARY_BRIDGES: Dict[str, List[tuple]] = {
    "food_delivery_commerce": [("payments_fintech", 0.45), ("banking_cards", 0.40), ("cobrand_cashback", 0.35)],
    "retail_ecommerce": [("payments_fintech", 0.45), ("banking_cards", 0.40), ("cobrand_cashback", 0.35)],
    "festive_promo": [("cobrand_cashback", 0.55), ("payments_fintech", 0.40), ("banking_cards", 0.40)],
    "travel_hospitality": [("banking_cards", 0.45), ("payments_fintech", 0.35), ("cobrand_cashback", 0.35)],
    "payments_fintech": [("cobrand_cashback", 0.45), ("food_delivery_commerce", 0.30), ("retail_ecommerce", 0.30)],
    "banking_cards": [("cobrand_cashback", 0.45), ("food_delivery_commerce", 0.25), ("retail_ecommerce", 0.25)],
}


class SemanticHybridEmbedder:
    """Zero-dependency dense semantic+lexical embedder for fast offline & unit routing.

    Splits the embedding space into:
    - Lexical hashed unigram/bigram features (first `dim - concept_slots` dims)
    - Semantic concept & cross-industry bridge activations (last `concept_slots` dims)
    """

    def __init__(self, dim: int = 384):
        self.dim = dim
        self._concept_names = list(SEMANTIC_CONCEPT_CLUSTERS.keys())
        self._concept_slots = 64
        self._lexical_dim = max(64, dim - self._concept_slots)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        cleaned = text.lower()
        return re.findall(r"[a-z0-9₹%]+(?:-[a-z0-9]+)?", cleaned)

    def _hash_bucket(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % self._lexical_dim

    def extract_concepts(self, text: str) -> Dict[str, float]:
        """Compute raw concept cluster activations for a piece of text."""
        lower = text.lower()
        tokens = set(self._tokenize(lower))
        scores: Dict[str, float] = {}

        for concept, keywords in SEMANTIC_CONCEPT_CLUSTERS.items():
            hits = 0.0
            for kw in keywords:
                if " " in kw or "-" in kw:
                    if kw in lower:
                        hits += 1.25
                elif kw in tokens:
                    hits += 1.0
            if hits > 0:
                scores[concept] = min(2.5, 0.8 + 0.45 * hits)

        # Apply gentle cross-vertical bridges so offers connect with payment/card partners
        bridged = dict(scores)
        for concept, val in scores.items():
            for target_concept, bridge_weight in COMPLEMENTARY_BRIDGES.get(concept, []):
                bridged[target_concept] = max(
                    bridged.get(target_concept, 0.0),
                    val * bridge_weight,
                )
        return bridged

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = self._tokenize(text)

        # 1. Lexical unigrams + bigrams (signed feature hashing to reduce collisions)
        for idx, tok in enumerate(tokens):
            bucket = self._hash_bucket(tok)
            vec[bucket] += 0.65
            if idx + 1 < len(tokens):
                bigram = f"{tok}_{tokens[idx + 1]}"
                b_bucket = self._hash_bucket(bigram)
                vec[b_bucket] += 0.50

        # 2. Semantic concept axes (4 dedicated dims per concept for high SNR)
        concepts = self.extract_concepts(text)
        for c_idx, concept_name in enumerate(self._concept_names):
            strength = concepts.get(concept_name, 0.0)
            if strength > 0.0:
                base_slot = self._lexical_dim + (c_idx * 4) % self._concept_slots
                for offset in range(4):
                    slot = self._lexical_dim + ((base_slot - self._lexical_dim + offset) % self._concept_slots)
                    vec[slot] += strength * 1.45

        return normalize_vector(vec)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return [self.embed(t) for t in texts]


class OpenAIEmbeddingProvider:
    """Optional production embedding provider backed by OpenAI Embeddings API."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", dim: int = 384):
        self.api_key = api_key
        self.model = model
        self.dim = dim

    def embed(self, text: str) -> List[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        resp = requests.post(
            "https://api.openai.com/v1/embeddings",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model, "input": texts, "dimensions": self.dim},
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        data.sort(key=lambda item: item["index"])
        return [normalize_vector(item["embedding"]) for item in data]
