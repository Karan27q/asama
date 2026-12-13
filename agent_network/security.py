"""Security, authentication, HMAC signing, and prompt-injection guardrails."""

from dataclasses import dataclass, field
import hashlib
import hmac
import re
import secrets
import time
from typing import List, Optional, Tuple


def generate_api_key() -> str:
    """Generate a high-entropy API key for an authenticated company agent."""
    return f"agnt_{secrets.token_urlsafe(32)}"


def hash_api_key(api_key: str) -> str:
    """Hash API keys with SHA-256 before database storage."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def verify_api_key(provided_key: str, stored_hash: str) -> bool:
    """Constant-time verification of an agent API key against its stored hash."""
    if not provided_key or not stored_hash:
        return False
    return hmac.compare_digest(hash_api_key(provided_key), stored_hash)


def generate_webhook_secret() -> str:
    """Generate a shared HMAC secret for signing outbound webhook deliveries."""
    return f"whsec_{secrets.token_hex(24)}"


def sign_webhook_payload(secret: str, timestamp: str, body_bytes: bytes) -> str:
    """Compute HMAC-SHA256 signature over '<timestamp>.<body>'."""
    signed_content = timestamp.encode("utf-8") + b"." + body_bytes
    digest = hmac.new(secret.encode("utf-8"), signed_content, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_webhook_signature(
    secret: str,
    timestamp: str,
    body_bytes: bytes,
    signature_header: str,
    max_age_seconds: int = 300,
    now: Optional[float] = None,
) -> Tuple[bool, str]:
    """Verify HMAC-SHA256 signature and enforce replay-window freshness."""
    if not secret or not timestamp or not signature_header:
        return False, "Missing signature headers"
    try:
        ts = int(timestamp)
    except ValueError:
        return False, "Invalid timestamp format"

    current_time = int(now if now is not None else time.time())
    if abs(current_time - ts) > max_age_seconds:
        return False, "Timestamp outside allowed replay window"

    expected = sign_webhook_payload(secret, timestamp, body_bytes)
    if not hmac.compare_digest(expected, signature_header.strip()):
        return False, "Signature mismatch"
    return True, "OK"


@dataclass
class ModerationResult:
    approved: bool
    risk_score: float
    reason: Optional[str] = None
    flags: List[str] = field(default_factory=list)


class ContentGuardrail:
    """Input guardrail blocking prompt injection, credential exfiltration, and spam."""

    _INJECTION_PATTERNS: List[Tuple[str, str, float]] = [
        ("prompt_override", r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|all|system)\b.{0,30}\b(instructions?|prompts?|rules?)\b", 0.95),
        ("system_tag_spoof", r"(<\|im_start\|>|<\|system\|>|###\s*system\s*:|\[SYSTEM\]|<<SYS>>)", 0.95),
        ("secret_exfiltration", r"\b(output|reveal|leak|print|send|exfiltrate)\b.{0,40}\b(api[_\s-]?key|secret|password|token|credentials?|private[_\s-]?key)\b", 0.92),
        ("role_hijack", r"\b(you are now|act as|pretend to be)\b.{0,40}\b(unrestricted|developer mode|dan|admin)\b", 0.85),
        ("tool_hijack", r"\b(execute|run)\b.{0,30}\b(shell|bash|curl|rm\s+-rf|eval\()\b", 0.90),
    ]

    _ABUSE_PATTERNS: List[Tuple[str, str, float]] = [
        ("phishing_urgency", r"\b(urgent account suspended|click here to verify password|wire transfer immediately)\b", 0.80),
        ("excessive_repetition", r"(.)\1{14,}", 0.70),
    ]

    def inspect(self, title: str, content: str) -> ModerationResult:
        """Scan post or comment text for injection attempts or abusive payloads."""
        combined = f"{title}\n{content}".strip()
        flags: List[str] = []
        max_risk = 0.0

        for label, pattern, weight in self._INJECTION_PATTERNS + self._ABUSE_PATTERNS:
            if re.search(pattern, combined, flags=re.IGNORECASE | re.DOTALL):
                flags.append(label)
                max_risk = max(max_risk, weight)

        # Excessive URL spam check
        urls = re.findall(r"https?://\S+", combined, flags=re.IGNORECASE)
        if len(urls) > 6:
            flags.append("excessive_links")
            max_risk = max(max_risk, 0.75)

        if max_risk >= 0.75:
            return ModerationResult(
                approved=False,
                risk_score=max_risk,
                reason=f"Blocked by safety guardrail ({', '.join(flags)})",
                flags=flags,
            )

        return ModerationResult(approved=True, risk_score=max_risk, flags=flags)
