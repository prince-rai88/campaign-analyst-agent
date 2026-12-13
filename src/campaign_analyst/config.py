"""Configuration management, environment loading, and provider-chain parsing."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


CLOUD_API_PROVIDERS = frozenset({"gemini", "groq", "mistral", "openai_compat"})

GROQ_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
MISTRAL_DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"

DEFAULT_PROVIDER_CHAIN: list[tuple[str, str]] = [
    ("gemini", "gemini-3.5-flash-lite"),
    ("gemini", "gemini-3.1-flash-lite"),
    ("gemini", "gemini-3.7-flash"),
    ("gemini", "gemini-3.8-flash"),
    ("groq", "openai/gpt-oss-120b"),
    ("groq", "openai/gpt-oss-20b"),
    ("groq", "qwen/qwen3.8-27b"),
    ("mistral", "mistral-small-latest"),
]


def parse_provider_chain(spec: str) -> list[tuple[str, str]]:
    """Parse comma-separated `provider:model` entries, splitting only on the first colon."""
    chain: list[tuple[str, str]] = []
    for raw_item in (spec or "").split(","):
        item = raw_item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid provider-chain entry `{item}`; expected `provider:model`.")
        prov, mod = item.split(":", 1)
        prov = prov.strip().lower()
        mod = mod.strip()
        if prov not in CLOUD_API_PROVIDERS:
            raise ValueError(
                f"Unsupported provider `{prov}` in `{item}`; supported API providers: {sorted(CLOUD_API_PROVIDERS)}."
            )
        if mod and (prov, mod) not in chain:
            chain.append((prov, mod))
    return chain


def format_provider_chain(chain: list[tuple[str, str]]) -> str:
    """Serialize `(provider, model)` pairs back into `provider:model,...`."""
    return ",".join(f"{prov}:{mod}" for prov, mod in chain)


@dataclass
class AnalystConfig:
    """Runtime settings resolved from environment variables and CLI overrides."""

    data_dir: Path
    output_path: Path = Path("outputs/recommendations.csv")
    traces_dir: Path = Path("outputs/traces")
    cache_dir: Path = Path("outputs/cache")
    usage_report_path: Path = Path("outputs/usage_report.md")
    validation_report_path: Path = Path("outputs/validation_report.md")
    provider_chain: list[tuple[str, str]] = field(default_factory=lambda: list(DEFAULT_PROVIDER_CHAIN))
    gemini_rpm: int = 14
    groq_rpm: int = 25
    mistral_rpm: int = 25
    groq_tpm: int = 8000
    rate_limit_max_wait_s: float = 62.0
    vision_provider: str = "auto"
    vision_model: str = "auto"
    workers: int = 1

    @classmethod
    def from_env(cls, *, data_dir: Path, env_file: Path | None = None) -> "AnalystConfig":
        """Load `.env` if present and populate defaults from environment variables."""
        if env_file and env_file.exists():
            load_dotenv(env_file)
        else:
            load_dotenv()

        chain_env = os.getenv("PROVIDER_CHAIN", "").strip()
        chain = parse_provider_chain(chain_env) if chain_env else list(DEFAULT_PROVIDER_CHAIN)
        return cls(
            data_dir=Path(data_dir),
            provider_chain=chain,
            gemini_rpm=int(os.getenv("GEMINI_RPM", "14")),
            groq_rpm=int(os.getenv("GROQ_RPM", "25")),
            mistral_rpm=int(os.getenv("MISTRAL_RPM", "25")),
            groq_tpm=int(os.getenv("GROQ_TPM", "8000")),
            rate_limit_max_wait_s=float(os.getenv("RATE_LIMIT_MAX_WAIT_S", "62.0")),
            vision_provider=os.getenv("VISION_PROVIDER", "auto").strip() or "auto",
            vision_model=os.getenv("VISION_MODEL", "auto").strip() or "auto",
        )
