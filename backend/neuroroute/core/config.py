"""Configuration loader and validator for NeuroRoute (Section 3, 10, 12AA, AY)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from neuroroute.core.schemas import (
    ArtifactError,
    ArtifactPolicy,
    ArtifactStatus,
    BillingStatus,
    BudgetSpec,
    ExecutionTopology,
)


def find_project_root() -> Path:
    """Locate the NeuroRoute project root containing config/."""
    env_root = os.getenv("NEUROROUTE_ROOT")
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "policy.yaml").exists():
            return parent
    return Path.cwd().resolve()


class RateLimitConfig(BaseModel):
    """Per-model rate limit configuration (Section 3, 12H)."""

    rpm: int = 30
    rpd: int = 1000
    tpm: int = 10000
    tpd: int = 100000


class ModelTierConfig(BaseModel):
    """Single model tier configuration (Section 3, 12AI, AZ)."""

    provider: str
    model_id: str
    family: str
    billing: BillingStatus = "unknown"
    capabilities: list[str] = Field(default_factory=lambda: ["text"])
    cost_units_per_1k_in: float = 0.1
    cost_units_per_1k_out: float = 0.3
    usd_per_1k_in: float | None = None
    usd_per_1k_out: float | None = None
    usd_per_1k_reasoning: float | None = None
    usd_per_image: float | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_reasoning_tokens: int = 0
    rate_limits: RateLimitConfig = Field(default_factory=RateLimitConfig)
    timeout_s: float = 30.0
    max_concurrency: int = 4
    fallback_chain: list[str] = Field(default_factory=list)


class ModelsConfig(BaseModel):
    """All configured live and mock model tiers."""

    tiers: dict[str, ModelTierConfig] = Field(default_factory=dict)
    mock_tiers: dict[str, ModelTierConfig] = Field(default_factory=dict)


class InputLimitsConfig(BaseModel):
    """Input validation limits (Section 10, 11)."""

    max_input_chars: int = 8000
    max_image_bytes: int = 5242880
    max_image_pixels: int = 12000000
    max_image_side_px: int = 4096
    max_audio_bytes: int = 10485760
    max_audio_seconds: int = 60


class FeaturesConfig(BaseModel):
    """Feature flags (Section 10, 12AF)."""

    vision: bool = True
    asr: bool = False


class FixedCostsConfig(BaseModel):
    """Fixed cost units for non-LLM components (Section 4)."""

    retrieve: float = 0.05
    calculator: float = 0.01
    date_math: float = 0.01
    vision_per_image: float = 0.6
    asr_per_second: float = 0.02


class PolicyConfig(BaseModel):
    """Routing, acceptance, budget, and safety policy (Section 10)."""

    tau_route: dict[str, float] = Field(
        default_factory=lambda: {"low": 0.70, "medium": 0.80, "high": 0.90}
    )
    tau_accept: dict[str, float] = Field(
        default_factory=lambda: {"low": 0.70, "medium": 0.78, "high": 0.88}
    )
    tau_abstain: float = 0.50
    epsilon: float = 0.03
    tau_kb: float = 0.55
    self_consistency_k: int = 3
    confidence_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "verifier": 0.40,
            "consistency": 0.25,
            "grounding": 0.20,
            "self_report": 0.05,
            "logprob": 0.05,
            "tool_agreement": 0.05,
        }
    )
    budget: BudgetSpec = Field(default_factory=BudgetSpec)
    allow_paid_providers: bool = False
    max_actual_cost_usd: float = 0.0
    execution_topology: ExecutionTopology = "single_process"
    shared_ledger_guaranteed: bool = True
    shared_spend_ledger_path: str | None = None
    authoritative_spend_ledger_path: str | None = None
    expected_ledger_id: str | None = None
    ledger_host_id: str | None = None
    billing_verification_ttl_s: int = 3600
    operator_billing_ttl_s: int = 3600
    operator_billing_max_age_s: int = 86400
    operator_billing_max_expiry_horizon_s: int = 86400
    pricing_max_age_s: int = 86400
    pricing_max_expiry_horizon_s: int = 86400
    capability_max_age_s: int = 3600
    capability_max_expiry_horizon_s: int = 3600
    input_limits: InputLimitsConfig = Field(default_factory=InputLimitsConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    fixed_costs: FixedCostsConfig = Field(default_factory=FixedCostsConfig)


class RetrievalConfig(BaseModel):
    """Hybrid retrieval configuration (Section 5.7, 12C, 12T, 12AJ)."""

    collection_name: str = "zentara_kb"
    chunk_tokens: int = 300
    chunk_overlap: int = 50
    top_k: int = 4
    dense_weight: float = 0.6
    bm25_weight: float = 0.4
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_norm_k: float = 5.0
    bm25_norm_k_provisional: bool = True
    tau_kb: float = 0.55
    tau_kb_provisional: bool = True
    trusted_domain_collections: list[str] = Field(default_factory=list)


class AppConfig(BaseModel):
    """Validated top-level NeuroRoute configuration."""

    project_root: Path
    models: ModelsConfig
    policy: PolicyConfig
    retrieval: RetrievalConfig
    provider_mode: str = "mock"
    cache_enabled: bool = True
    env: str = "dev"
    debug: bool = False
    admin_token: str = ""
    embedder: str = "tfidf"
    artifact_policy: ArtifactPolicy = ArtifactPolicy.AUTO
    artifact_status: ArtifactStatus = ArtifactStatus.COLD_START


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def load_config(
    project_root: Path | None = None,
    artifact_policy: ArtifactPolicy = ArtifactPolicy.AUTO,
) -> AppConfig:
    """Load and validate models.yaml, policy.yaml (plus policy.tuned.yaml per policy),
    retrieval.yaml, and environment overrides (12AA, AY)."""
    root = (project_root or find_project_root()).resolve()
    load_dotenv(root / ".env", override=False)

    models_data = _load_yaml(root / "config" / "models.yaml")
    policy_data = _load_yaml(root / "config" / "policy.yaml")
    retrieval_data = _load_yaml(root / "config" / "retrieval.yaml")

    tuned_policy_path = root / "config" / "policy.tuned.yaml"
    trusted_router_path = root / "backend" / "data" / "models" / "trusted" / "router.joblib"

    artifact_status = ArtifactStatus.COLD_START

    if artifact_policy == ArtifactPolicy.NEVER:
        artifact_status = ArtifactStatus.IGNORED_BY_POLICY
    elif artifact_policy == ArtifactPolicy.REQUIRED:
        if not tuned_policy_path.exists():
            raise ArtifactError(
                f"artifact_policy=required but tuned policy not found at {tuned_policy_path}"
            )
        try:
            tuned_data = _load_yaml(tuned_policy_path)
            if not tuned_data:
                raise ArtifactError(f"Tuned policy file is empty or invalid: {tuned_policy_path}")
        except ArtifactError:
            raise
        except Exception as exc:
            raise ArtifactError(
                f"Failed to parse tuned policy at {tuned_policy_path}: {exc}"
            ) from exc
        policy_data.update(tuned_data)
        if trusted_router_path.exists():
            artifact_status = ArtifactStatus.TRAINED_TRUSTED
        else:
            artifact_status = ArtifactStatus.TUNED_POLICY
    else:  # AUTO
        if tuned_policy_path.exists():
            tuned_data = _load_yaml(tuned_policy_path)
            policy_data.update(tuned_data)
            artifact_status = (
                ArtifactStatus.TRAINED_TRUSTED
                if trusted_router_path.exists()
                else ArtifactStatus.TUNED_POLICY
            )
        elif trusted_router_path.exists():
            artifact_status = ArtifactStatus.TRAINED_TRUSTED
        else:
            artifact_status = ArtifactStatus.COLD_START

    policy = PolicyConfig.model_validate(policy_data)

    # Environment overrides for spend safety
    env_allow_paid = os.getenv("NEUROROUTE_ALLOW_PAID_PROVIDERS")
    if env_allow_paid is not None:
        policy.allow_paid_providers = env_allow_paid.strip().lower() in ("1", "true", "yes")

    env_max_usd = os.getenv("NEUROROUTE_MAX_ACTUAL_COST_USD")
    if env_max_usd is not None and env_max_usd.strip() != "":
        policy.max_actual_cost_usd = float(env_max_usd)

    env_ledger = os.getenv("NEUROROUTE_SHARED_SPEND_LEDGER")
    if env_ledger is not None and env_ledger.strip() != "":
        policy.shared_spend_ledger_path = env_ledger.strip()

    env_auth_ledger = os.getenv("NEUROROUTE_AUTHORITATIVE_SPEND_LEDGER")
    if env_auth_ledger is not None and env_auth_ledger.strip() != "":
        policy.authoritative_spend_ledger_path = env_auth_ledger.strip()

    env_exp_ledger_id = os.getenv("NEUROROUTE_EXPECTED_LEDGER_ID")
    if env_exp_ledger_id is not None and env_exp_ledger_id.strip() != "":
        policy.expected_ledger_id = env_exp_ledger_id.strip()

    env_host_id = os.getenv("NEUROROUTE_HOST_ID")
    if env_host_id is not None and env_host_id.strip() != "":
        policy.ledger_host_id = env_host_id.strip()

    env_op_ttl = os.getenv("NEUROROUTE_OPERATOR_BILLING_TTL_S")
    if env_op_ttl is not None and env_op_ttl.strip() != "":
        policy.operator_billing_ttl_s = int(env_op_ttl)

    env_topo = os.getenv("NEUROROUTE_EXECUTION_TOPOLOGY")
    if env_topo is not None and env_topo.strip() != "":
        topo_norm = env_topo.strip().lower()
        if topo_norm not in ("single_process", "multi_process_single_host", "multi_host"):
            raise ValueError(f"Unsupported NEUROROUTE_EXECUTION_TOPOLOGY: {env_topo!r}")
        policy.execution_topology = topo_norm  # type: ignore[assignment]

    provider_mode = os.getenv("NEUROROUTE_PROVIDER_MODE", "mock").strip().lower()
    if provider_mode not in ("auto", "mock"):
        provider_mode = "mock"

    cache_enabled = os.getenv("NEUROROUTE_CACHE", "on").strip().lower() != "off"
    env = os.getenv("NEUROROUTE_ENV", "dev").strip().lower()
    debug = os.getenv("NEUROROUTE_DEBUG", "0").strip().lower() in ("1", "true", "yes")
    admin_token = os.getenv("NEUROROUTE_ADMIN_TOKEN", "").strip()
    embedder = os.getenv("NEUROROUTE_EMBEDDER", "tfidf").strip().lower()

    return AppConfig(
        project_root=root,
        models=ModelsConfig.model_validate(models_data),
        policy=policy,
        retrieval=RetrievalConfig.model_validate(retrieval_data),
        provider_mode=provider_mode,
        cache_enabled=cache_enabled,
        env=env,
        debug=debug,
        admin_token=admin_token,
        embedder=embedder,
        artifact_policy=artifact_policy,
        artifact_status=artifact_status,
    )
