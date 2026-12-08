"""Structured provider adapter, adapted from Modern AutoCrit's JSON boundary."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from pydantic import BaseModel


class ProviderUnavailable(RuntimeError):
    pass


def local_configuration(root: Path) -> dict:
    from dotenv import dotenv_values

    configured = os.environ.get("TRIALIGN_ENV_FILE")
    paths = [Path(configured)] if configured else [root / ".env"]
    values = {}
    origin = "environment"
    for path in paths:
        if path.is_file():
            values = {k: v for k, v in dotenv_values(path).items() if v}
            origin = "explicit environment file" if configured else "TriAlign .env"
            break
    values.update({k: v for k, v in os.environ.items() if k.startswith(("OPENAI_", "TRIALIGN_"))})
    return {
        "api_key": values.get("OPENAI_API_KEY", ""),
        "model": values.get("TRIALIGN_JUDGE_MODEL", values.get("OPENAI_MODEL", "gpt-4o-mini")),
        "critic_model": values.get("TRIALIGN_CRITIC_MODEL")
        or values.get("TRIALIGN_JUDGE_MODEL", values.get("OPENAI_MODEL", "gpt-4o-mini")),
        "base_url": values.get("OPENAI_BASE_URL"),
        "importance_model_path": values.get("TRIALIGN_IMPORTANCE_MODEL_PATH"),
        "origin": origin,
    }


def available_provider_models(configuration: dict) -> dict:
    """Read the configured provider's model catalog without generating text."""
    configured = sorted({configuration["model"], configuration["critic_model"]})
    fallback = {"models": configured, "source": "configured", "api_confirmed": False}
    if not configuration.get("api_key"):
        return {**fallback, "message": "No API key: showing configured names only."}
    from openai import OpenAI

    try:
        with OpenAI(
            api_key=configuration["api_key"],
            base_url=configuration.get("base_url"),
            timeout=10,
            max_retries=0,
        ) as client:
            ids = {item.id for item in client.models.list().data}
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        reason = f"HTTP {status}" if status else "connection or catalog error"
        return {**fallback, "message": f"API model listing unavailable ({reason}); "
                "showing configured names only."}
    # Discovery is not a guarantee of Responses/structured-output compatibility.
    prefixes = ("gpt-", "chatgpt-", "o1", "o3", "o4", "claude", "gemini", "llama",
                "mistral", "qwen", "deepseek")
    excluded = ("embedding", "audio", "realtime", "transcribe", "tts", "image", "search")
    choices = sorted(name for name in ids if name.lower().startswith(prefixes)
                     and not any(part in name.lower() for part in excluded))
    if not choices:
        return {**fallback, "message": "The API returned no recognized text-model IDs; "
                "showing configured names only."}
    return {
        "models": choices,
        "configured_models": configured,
        "source": "api",
        "api_confirmed": True,
        "message": "API-reported text models. Listing does not guarantee structured-output "
                   "support or inference access for this key.",
    }


class OpenAIProvider:
    name = "openai"
    version = "responses-structured-1"

    def __init__(self, configuration: dict):
        from openai import OpenAI

        if not configuration.get("api_key"):
            raise ProviderUnavailable("No OpenAI credential is configured.")
        self.model = configuration["model"]
        self.critic_model = configuration.get("critic_model") or self.model
        self.client = OpenAI(
            api_key=configuration["api_key"],
            base_url=configuration.get("base_url"),
            timeout=35,
            max_retries=0,
        )
        self.usage_ledger = []
        self.calls = 0
        self.resolved_models = []
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def generate(
        self,
        role: str,
        instructions: str,
        payload: dict,
        schema: type[BaseModel],
        *,
        timeout_seconds: float = 35,
        max_output_tokens: int = 1800,
    ) -> BaseModel:
        # Call and revision budgets are enforced by the orchestrator, not SDK retries.
        self.calls += 1
        started = time.perf_counter()
        critic_role = role in {
            "criterion_critic_assessment",
            "criterion_critique",
            "criterion_score_assessment",
            "criterion_score_critique",
        }
        agent = "critic" if critic_role else "judge"
        entry = {
            "agent": agent,
            "role": role,
            "requested_model": self.critic_model if agent == "critic" else self.model,
            "resolved_model": None,
            "usage": None,
        }
        try:
            response = self.client.responses.create(
                model=self.critic_model if critic_role else self.model,
                instructions=instructions,
                input=json.dumps(payload, ensure_ascii=False),
                text={
                    "format": {
                        "type": "json_schema",
                        "name": role,
                        "schema": schema.model_json_schema(),
                        "strict": True,
                    }
                },
                max_output_tokens=max_output_tokens,
                store=False,
                timeout=max(1, timeout_seconds),
            )
        except Exception as exc:
            entry["error_type"] = type(exc).__name__
            entry["error_code"] = getattr(exc, "code", None)
            entry["http_status"] = getattr(exc, "status_code", None)
            response = getattr(exc, "response", None)
            retry_after = getattr(response, "headers", {}).get("retry-after")
            try:
                entry["retry_after_seconds"] = float(retry_after) if retry_after else None
            except (ValueError, TypeError):
                entry["retry_after_seconds"] = None
            raise
        finally:
            entry["elapsed_seconds"] = round(time.perf_counter() - started, 6)
            self.usage_ledger.append(entry)
        entry["resolved_model"] = response.model
        entry["response_status"] = response.status
        if response.usage:
            details = getattr(response.usage, "input_tokens_details", None)
            entry["usage"] = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "cached_input_tokens": getattr(details, "cached_tokens", None),
                "cache_write_tokens": getattr(details, "cache_write_tokens", 0),
            }
            self.usage["input_tokens"] += response.usage.input_tokens
            self.usage["output_tokens"] += response.usage.output_tokens
        if response.model not in self.resolved_models:
            self.resolved_models.append(response.model)
        if response.status != "completed" or not response.output_text:
            raise ProviderUnavailable("Provider returned an incomplete or refused response.")
        return schema.model_validate_json(response.output_text)
