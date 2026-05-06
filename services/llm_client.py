"""LLM client — Bedrock when configured, deterministic mock otherwise."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


class LLMInvocationError(RuntimeError):
    pass


@dataclass
class BedrockConfig:
    region: str
    model_id: str
    access_key_id: Optional[str] = None
    secret_access_key: Optional[str] = None
    session_token: Optional[str] = None
    max_tokens: int = 600
    temperature: float = 0.3


class BedrockLLMClient:
    """Real Bedrock client. Sends a single user-message turn."""

    def __init__(self, config: BedrockConfig) -> None:
        import boto3

        kwargs = {"region_name": config.region}
        if config.access_key_id and config.secret_access_key:
            kwargs.update(
                aws_access_key_id=config.access_key_id,
                aws_secret_access_key=config.secret_access_key,
            )
        if config.session_token:
            kwargs["aws_session_token"] = config.session_token
        self._config = config
        self._client = boto3.session.Session(**kwargs).client("bedrock-runtime")

    def generate(self, *, prompt: str, max_tokens: Optional[int] = None,
                 temperature: Optional[float] = None) -> str:
        from botocore.exceptions import BotoCoreError, ClientError

        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens or self._config.max_tokens,
            "temperature": temperature if temperature is not None else self._config.temperature,
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        })
        try:
            response = self._client.invoke_model(modelId=self._config.model_id, body=body)
        except (BotoCoreError, ClientError) as exc:
            raise LLMInvocationError(str(exc)) from exc
        payload = json.loads(response["body"].read())
        blocks = payload.get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


class MockLLMClient:
    """Returns deterministic, pretty-printed text. Useful for laptop demos.

    Generates outreach drafts and recommendations from the prompt's structured
    payload without a real LLM. The output looks plausible enough to walk through
    the four-moment narrative without AWS credentials.
    """

    def generate(self, *, prompt: str, max_tokens: Optional[int] = None,
                 temperature: Optional[float] = None) -> str:
        if "OUTREACH_DRAFT" in prompt:
            return self._mock_outreach(prompt)
        if "RECOMMENDATION" in prompt:
            return self._mock_recommendation(prompt)
        if "SUMMARISE_MEMORY" in prompt:
            return self._mock_memory_summary(prompt)
        return "[mock-llm] " + prompt[:240].replace("\n", " ")

    @staticmethod
    def _mock_outreach(prompt: str) -> str:
        payload = _extract_payload(prompt)
        name = payload.get("candidate_name", "there")
        role = payload.get("role", "the role")
        company = payload.get("company", "our team")
        hooks = payload.get("hooks", [])
        hook_line = hooks[0] if hooks else "your background looks like a great match"
        return (
            f"Hi {name},\n\n"
            f"I came across your profile and was struck by how closely it lines up with the "
            f"{role} opening on {company}. Specifically, {hook_line}.\n\n"
            f"Open to a 15-minute call this week? Happy to share comp band and team detail.\n\n"
            f"Best,\nTalent Scout"
        )

    @staticmethod
    def _mock_recommendation(prompt: str) -> str:
        payload = _extract_payload(prompt)
        candidates = payload.get("candidates", [])
        if not candidates:
            return "No candidates passed the filter."
        lines = ["Top matches:"]
        for c in candidates[:5]:
            score = c.get("fit_score", 0)
            lines.append(
                f"  • {c.get('name', 'Candidate')} — {c.get('headline', '')} "
                f"(fit={score:.2f}, signal: {c.get('reason', 'strong skill overlap')})"
            )
        return "\n".join(lines)

    @staticmethod
    def _mock_memory_summary(prompt: str) -> str:
        payload = _extract_payload(prompt)
        items = payload.get("memories", [])
        if not items:
            return "No prior preferences on file."
        bullets = [f"  - {m}" for m in items[:5]]
        return "Recalled preferences:\n" + "\n".join(bullets)


def _extract_payload(prompt: str) -> dict:
    """Pulls a JSON payload out of a prompt that ends with ```json ... ``` block."""
    start = prompt.find("{")
    end = prompt.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        return json.loads(prompt[start : end + 1])
    except Exception:
        return {}


def build_llm_client(*, settings) -> object:
    if settings.use_mock:
        logger.info("LLM client: MOCK")
        return MockLLMClient()
    cfg = BedrockConfig(
        region=settings.aws_region,
        model_id=settings.bedrock_model_id,
        access_key_id=settings.aws_access_key_id,
        secret_access_key=settings.aws_secret_access_key,
        session_token=settings.aws_session_token,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
    )
    try:
        return BedrockLLMClient(cfg)
    except Exception as exc:
        logger.warning("Bedrock unavailable (%s) — falling back to MockLLMClient.", exc)
        return MockLLMClient()
