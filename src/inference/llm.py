"""
Unified LLM integration.

config/profiles.yaml:
  providers: Endpoint definition. URL and key are sourced from the environment / .env file:
             <PREFIX>_BASE_URL (required), <PREFIX>_API_KEY (optional)
             PREFIX = env_prefix, or the provider name in uppercase.
  profiles:    Provider + model name + tuning parameters.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field

CONFIG_PATH = Path(os.getenv("LLM_CONFIG", PROJECT_ROOT / "config" / "profiles.yaml"))


# --- YAML-Schema --------------------------------

class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    env_prefix: str | None = None


class ProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    temperature: float = 0.0
    seed: int | None = 42
    timeout: float = 300
    max_retries: int = 2
    extra_body: dict = Field(default_factory=dict)


# --- Resolved profile ------------

@dataclass(frozen=True)
class ResolvedProfile:
    name: str
    provider: str
    base_url: str
    model: str
    api_key: str
    temperature: float
    seed: int | None
    timeout: float
    max_retries: int
    extra_body: dict = field(default_factory=dict)


# --- Resolution ----------------------------------------------------------------

def _env_prefix(provider: str, override: str | None) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", (override or provider).upper()).strip("_")


def _env(prefix: str, key: str, *, default: str | None = None) -> str:
    var = f"{prefix}_{key}"
    val = (os.getenv(var) or "").strip()
    if val:
        return val
    if default is not None:
        return default
    raise RuntimeError(f"Environment variable '{var}' is missing or empty (check .env).")


def _read_config() -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    for key in ("profiles", "providers"):
        if not isinstance(cfg.get(key), dict) or not cfg[key]:
            raise ValueError(f"'{key}' is missing or empty in {CONFIG_PATH}.")
    return cfg


def load_profile(name: str | None = None) -> ResolvedProfile:
    cfg = _read_config()
    name = name or os.getenv("LLM_PROFILE") or cfg.get("default")
    if not name:
        raise ValueError(f"No profile specified and no 'default' in {CONFIG_PATH}.")

    profiles, providers = cfg["profiles"], cfg["providers"]
    if name not in profiles:
        raise KeyError(f"Profile '{name}' not in {CONFIG_PATH}. Available: {list(profiles)}")

    pc = ProfileConfig(**(profiles[name] or {}))
    if pc.provider not in providers:
        raise KeyError(
            f"Profile '{name}' refers to an unknown provider '{pc.provider}'. "
            f"Available: {list(providers)}"
        )

    prov = ProviderConfig(**(providers[pc.provider] or {}))
    prefix = _env_prefix(pc.provider, prov.env_prefix)

    return ResolvedProfile(
        name=name,
        provider=pc.provider,
        base_url=_env(prefix, "BASE_URL").rstrip("/"),
        model=pc.model,
        api_key=_env(prefix, "API_KEY", default="EMPTY"),
        temperature=pc.temperature,
        seed=pc.seed,
        timeout=pc.timeout,
        max_retries=pc.max_retries,
        extra_body=pc.extra_body,
    )

# TODO: return init_chat_model(**params) -> BaseChatModel
# TODO: filter None params and add provider specific param handling
# TODO: add model_provider in profile config -> provider langchain-package needs to be installed!
def get_llm(profile: str | ResolvedProfile | None = None, **overrides) -> ChatOpenAI:
    """LangChain chat model. Accepts a profile name or an already resolved profile."""
    p = profile if isinstance(profile, ResolvedProfile) else load_profile(profile)
    params = dict(
        base_url=p.base_url,
        api_key=p.api_key,
        model=p.model,
        temperature=p.temperature,
        seed=p.seed,
        timeout=p.timeout,
        max_retries=p.max_retries,
        extra_body=p.extra_body or None,
        stream_usage=True,
    )
    params.update(overrides)
    return ChatOpenAI(**params)