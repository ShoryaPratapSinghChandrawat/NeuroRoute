"""Preflight checks and final-test lock lifecycle (12Z, 12AC, Phase 3A)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import uuid
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
)

from neuroroute.core.config import AppConfig
from neuroroute.core.schemas import ProviderMode
from neuroroute.eval.dataset_builder import load_dataset
from neuroroute.eval.freeze import (
    PROTECTED_EVAL_FILES,
    FreezeIntegrityError,
    _git_head_commit,
    _hash_performance_files,
    check_clean_performance_tree,
)
from neuroroute.eval.run_eval import CORE_MODES, estimate_eval_calls

_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class FreezeModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    provider: StrictStr
    model_id: StrictStr
    family: StrictStr
    billing: StrictStr


class FreezeRetrievalEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    bm25_norm_k: StrictFloat | StrictInt
    tau_kb: StrictFloat | StrictInt
    tau_kb_provisional: StrictBool


class FreezeManifest(BaseModel):
    """Strict schema for freeze_manifest[.mock].json (NR-CODEX-003)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: StrictStr
    mode: StrictStr
    created_at: StrictStr
    git_commit: StrictStr
    dataset_version: StrictStr
    test_group_hash: StrictStr
    models: dict[StrictStr, FreezeModelEntry]
    retrieval: FreezeRetrievalEntry
    file_hashes: dict[StrictStr, StrictStr]
    manifest_hash: StrictStr


def validate_freeze_manifest(
    raw_data: Any,
    *,
    config: AppConfig,
    provider_mode: ProviderMode,
    recomputed_test_group_hash: str | None,
    recomputed_dataset_version: str | None = None,
    dataset_meta: dict[str, Any] | None = None,
    check_clean_tree: bool = True,
) -> tuple[FreezeManifest | None, list[str]]:
    """Strictly validate freeze manifest structure, types, fields, and cryptographic hashes."""
    errors: list[str] = []
    if not isinstance(raw_data, dict):
        return None, [
            f"Freeze manifest invalid type: expected JSON object, got {type(raw_data).__name__}."
        ]

    try:
        manifest = FreezeManifest.model_validate(raw_data)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
            errors.append(f"Freeze manifest schema error at '{loc}': {err.get('msg')}")
        return None, errors

    if manifest.schema_version != "1.0":
        errors.append(
            f"Freeze manifest unsupported schema_version: {manifest.schema_version!r} "
            "(expected '1.0')."
        )

    expected_mode = "mock_dev" if provider_mode == "mock" else "live_final"
    if manifest.mode != expected_mode:
        errors.append(
            f"Freeze manifest mode mismatch: manifest={manifest.mode!r}, "
            f"expected={expected_mode!r}."
        )

    if not manifest.created_at.strip():
        errors.append("Freeze manifest 'created_at' must be non-empty.")
    else:
        try:
            datetime.fromisoformat(manifest.created_at)
        except ValueError:
            errors.append(
                f"Freeze manifest 'created_at' is not valid ISO-8601: {manifest.created_at!r}."
            )

    commit = manifest.git_commit.strip()
    if not commit or commit in {"HEAD"}:
        errors.append(f"Freeze manifest 'git_commit' is invalid: {manifest.git_commit!r}.")
    else:
        try:
            head_commit = _git_head_commit(config.project_root, strict=check_clean_tree)
        except FreezeIntegrityError as exc:
            errors.append(f"Cannot verify freeze manifest git_commit against HEAD: {exc}")
            head_commit = None

        if check_clean_tree and commit.lower() == "unknown":
            errors.append(
                "Freeze manifest 'git_commit' cannot be 'unknown' "
                "when strict tree check is enabled."
            )
        if head_commit is not None and head_commit != "unknown" and commit != head_commit:
            errors.append(
                f"Freeze manifest commit mismatch: manifest={commit}, HEAD={head_commit}."
            )

    ds_ver = manifest.dataset_version.strip()
    if not _HEX16_RE.match(ds_ver):
        errors.append(
            "Freeze manifest 'dataset_version' must be 16 lowercase hex chars, "
            f"got {manifest.dataset_version!r}."
        )
    else:
        if recomputed_dataset_version is not None and ds_ver != recomputed_dataset_version:
            errors.append(
                f"dataset_version mismatch vs freeze manifest: "
                f"manifest={ds_ver!r}, recomputed={recomputed_dataset_version!r}."
            )
        if dataset_meta is not None:
            meta_ver = dataset_meta.get("dataset_version")
            if not isinstance(meta_ver, str) or ds_ver != meta_ver.strip():
                errors.append(
                    f"Freeze manifest dataset_version mismatch: manifest={ds_ver!r}, "
                    f"meta={meta_ver!r}."
                )

    if not _HEX16_RE.match(manifest.test_group_hash):
        errors.append(
            "Freeze manifest 'test_group_hash' must be 16 lowercase hex chars, "
            f"got {manifest.test_group_hash!r}."
        )
    elif (
        recomputed_test_group_hash is not None
        and manifest.test_group_hash != recomputed_test_group_hash
    ):
        errors.append(
            f"test_group_hash mismatch vs freeze manifest: "
            f"manifest={manifest.test_group_hash}, recomputed={recomputed_test_group_hash}."
        )

    expected_models = {
        tier: {
            "provider": tcfg.provider,
            "model_id": tcfg.model_id,
            "family": tcfg.family,
            "billing": tcfg.billing,
        }
        for tier, tcfg in config.models.tiers.items()
    }
    if not manifest.models:
        errors.append("Freeze manifest 'models' must be non-empty.")
    else:
        actual_models = {tier: entry.model_dump() for tier, entry in manifest.models.items()}
        for tier, entry in actual_models.items():
            if any(not str(val).strip() for val in entry.values()):
                errors.append(f"Freeze manifest models.{tier} contains empty fields.")
        if actual_models != expected_models:
            errors.append("Freeze manifest 'models' mismatch vs config/models.yaml.")

    ret = manifest.retrieval
    if (
        not math.isfinite(float(ret.bm25_norm_k))
        or not math.isfinite(float(ret.tau_kb))
        or not math.isclose(
            float(ret.bm25_norm_k),
            float(config.retrieval.bm25_norm_k),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        or not math.isclose(
            float(ret.tau_kb), float(config.retrieval.tau_kb), rel_tol=0.0, abs_tol=1e-12
        )
        or ret.tau_kb_provisional != bool(config.retrieval.tau_kb_provisional)
    ):
        errors.append("Freeze manifest 'retrieval' mismatch vs config/retrieval.yaml.")

    if not manifest.file_hashes:
        errors.append("Freeze manifest 'file_hashes' must be non-empty.")
    else:
        bad_hash_keys = [
            k for k, v in manifest.file_hashes.items() if not k.strip() or not _HEX16_RE.match(v)
        ]
        if bad_hash_keys:
            bad_preview = ", ".join(sorted(bad_hash_keys)[:5])
            errors.append(f"Freeze manifest 'file_hashes' has invalid entries: {bad_preview}")
        cur_hashes = _hash_performance_files(config.project_root)
        missing_protected = [
            rel for rel in PROTECTED_EVAL_FILES if rel not in manifest.file_hashes
        ]
        if missing_protected:
            errors.append(
                "Freeze manifest 'file_hashes' missing protected eval files: "
                f"{', '.join(missing_protected)}"
            )
        if cur_hashes != manifest.file_hashes:
            changed = sorted(
                k
                for k in (set(cur_hashes) | set(manifest.file_hashes))
                if cur_hashes.get(k) != manifest.file_hashes.get(k)
            )
            errors.append(
                f"Freeze manifest file_hashes mismatch for: {', '.join(changed[:10])}"
            )

    if not _HEX64_RE.match(manifest.manifest_hash):
        errors.append(
            "Freeze manifest 'manifest_hash' must be 64 lowercase hex chars, "
            f"got {manifest.manifest_hash!r}."
        )
    else:
        body = {k: v for k, v in raw_data.items() if k != "manifest_hash"}
        expected_manifest_hash = hashlib.sha256(
            json.dumps(body, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if manifest.manifest_hash != expected_manifest_hash:
            errors.append(
                "Freeze manifest 'manifest_hash' mismatch vs recomputed SHA-256 of manifest body."
            )

    return manifest, errors


def lock_path_for(project_root: Path, provider_mode: ProviderMode) -> Path:
    """Separate lock files for MOCK plumbing vs LIVE final test (12Z)."""
    fname = "test_run_lock.mock.json" if provider_mode == "mock" else "test_run_lock.json"
    return project_root / "results" / fname


def guard_path_for(project_root: Path, provider_mode: ProviderMode) -> Path:
    """Dedicated OS-level interprocess guard file for MOCK vs LIVE final test."""
    fname = "test_run_lock.mock.guard" if provider_mode == "mock" else "test_run_lock.guard"
    return project_root / "results" / fname


class LockContentionError(RuntimeError):
    """Raised when an exclusive final-test lock is already held by another process."""


_IN_PROC_LOCK_MAP: dict[str, threading.Lock] = {}
_IN_PROC_LOCK_MUTEX = threading.Lock()


def _in_process_lock(key: str) -> threading.Lock:
    with _IN_PROC_LOCK_MUTEX:
        if key not in _IN_PROC_LOCK_MAP:
            _IN_PROC_LOCK_MAP[key] = threading.Lock()
        return _IN_PROC_LOCK_MAP[key]


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to disk via same-directory temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            with suppress(OSError):
                Path(tmp_path).unlink()
        raise


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write pretty-printed JSON object with trailing newline."""
    atomic_write_text(path, json.dumps(data, indent=2) + "\n")


class ExclusiveProcessGuard:
    """Cross-process & intra-process non-blocking OS exclusive file lock (Windows & POSIX)."""

    def __init__(self, guard_path: Path) -> None:
        self.guard_path = guard_path.resolve()
        self._thread_lock = _in_process_lock(str(self.guard_path))
        self._thread_held = False
        self._fd: int | None = None

    def __enter__(self) -> ExclusiveProcessGuard:
        if not self._thread_lock.acquire(blocking=False):
            raise LockContentionError(
                f"Final evaluation lock already active in this process ({self.guard_path.name})."
            )
        self._thread_held = True
        try:
            self.guard_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.guard_path), os.O_CREAT | os.O_RDWR, 0o666)
            try:
                if os.name == "nt":
                    import msvcrt

                    if os.fstat(fd).st_size == 0:
                        os.write(fd, b"1")
                        os.fsync(fd)
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                with suppress(OSError):
                    os.close(fd)
                raise LockContentionError(
                    f"Exclusive final-evaluation lock is held by another process "
                    f"({self.guard_path.name})."
                ) from exc
            self._fd = fd
            return self
        except BaseException:
            if self._thread_held:
                self._thread_held = False
                self._thread_lock.release()
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if self._fd is not None:
                fd = self._fd
                self._fd = None
                try:
                    if os.name == "nt":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        with suppress(OSError):
                            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        with suppress(OSError):
                            fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    with suppress(OSError):
                        os.close(fd)
        finally:
            if self._thread_held:
                self._thread_held = False
                self._thread_lock.release()


def manifest_path_for(project_root: Path, provider_mode: ProviderMode) -> Path:
    fname = "freeze_manifest.mock.json" if provider_mode == "mock" else "freeze_manifest.json"
    return project_root / "results" / fname


def assess_live_readiness(
    config: AppConfig,
    *,
    spend_ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Read-only inspection of NEUROROUTE_ATTEST_KEY, billing & capability attestations,
    and family independence (no network calls, no lock mutation)."""
    from neuroroute.providers.base import KNOWN_PAID_MODEL_IDS, _tier_has_paid_usd_rates
    from neuroroute.providers.registry import ProviderRegistry, runtime_spend_ledger_path

    ledger_p = (
        spend_ledger_path
        if spend_ledger_path is not None
        else runtime_spend_ledger_path(config)
    )
    reg = ProviderRegistry(config, spend_ledger_path=ledger_p)
    guard = reg.spend_guard
    now = datetime.now(UTC)

    tier_readiness: dict[str, dict[str, Any]] = {}
    op_valid_tiers: list[str] = []
    cap_valid_tiers: list[str] = []
    blockers: list[str] = []

    if guard._local_operator_key_error:
        blockers.append(guard._local_operator_key_error)

    for t_name, t_cfg in config.models.tiers.items():
        if t_name == "ASR" and not config.policy.features.asr:
            continue
        if t_name == "VIS" and not config.policy.features.vision:
            continue
        has_key = reg._provider_has_key(t_cfg.provider)
        b_ver = guard.get_billing_verification(
            t_cfg.provider, t_cfg.model_id, tier=t_name, now=now
        )
        c_ver = guard.get_generation_capability(t_cfg.provider, t_cfg.model_id, now=now)

        is_paid = (
            t_cfg.billing == "paid"
            or _tier_has_paid_usd_rates(t_cfg)
            or t_cfg.model_id.strip().lower() in KNOWN_PAID_MODEL_IDS
        )
        op_free = bool(b_ver.get("operator_attested_free") and b_ver.get("verified"))
        op_valid = bool(b_ver.get("operator_attestation_valid"))
        billing_ok = bool(
            (not is_paid) and b_ver.get("verified") and b_ver.get("verified_billing") == "free"
        )
        cap_ok = bool(c_ver.get("verified"))
        if op_valid and op_free:
            op_valid_tiers.append(t_name)
        if cap_ok:
            cap_valid_tiers.append(t_name)

        if not has_key:
            blockers.append(f"Tier {t_name} ({t_cfg.provider}): missing API key.")
        if is_paid:
            blockers.append(
                f"Tier {t_name} ({t_cfg.provider}/{t_cfg.model_id}): paid_dispatch_not_supported."
            )
        elif not billing_ok:
            blockers.append(
                f"Tier {t_name} ({t_cfg.provider}/{t_cfg.model_id}): unverified billing "
                f"({b_ver.get('reason')})."
            )
        if not cap_ok:
            blockers.append(
                f"Tier {t_name} ({t_cfg.provider}/{t_cfg.model_id}): generation capability "
                f"{c_ver.get('status')} ({c_ver.get('reason')})."
            )

        tier_readiness[t_name] = {
            "provider": t_cfg.provider,
            "model_id": t_cfg.model_id,
            "configured_billing": t_cfg.billing,
            "key_configured": has_key,
            "billing_verified": billing_ok,
            "billing_classification": (
                "paid_disabled"
                if is_paid
                else str(b_ver.get("billing_classification") or "unverified")
            ),
            "operator_attested_free": op_free,
            "operator_attestation_valid": op_valid,
            "billing_reason": b_ver.get("reason"),
            "generation_capability_verified": cap_ok,
            "generation_capability_status": c_ver.get("status"),
            "generation_capability_reason": c_ver.get("reason"),
        }

    m_cfg = config.models.tiers.get("M")
    l_cfg = config.models.tiers.get("L")
    v_cfg = config.models.tiers.get("V")
    if m_cfg is not None and l_cfg is not None and m_cfg.model_id == l_cfg.model_id:
        blockers.append(
            f"Model tier collision: M and L both resolve to '{l_cfg.model_id}'."
        )

    gen_fams: set[str] = set()
    ver_fams: set[str] = set()
    if l_cfg is not None:
        gen_fams.add(reg._resolve_underlying_family(l_cfg))
        for fb in l_cfg.fallback_chain:
            if fb in config.models.tiers:
                gen_fams.add(reg._resolve_underlying_family(config.models.tiers[fb]))
    if v_cfg is not None:
        ver_fams.add(reg._resolve_underlying_family(v_cfg))
        for fb in v_cfg.fallback_chain:
            if fb in config.models.tiers:
                ver_fams.add(reg._resolve_underlying_family(config.models.tiers[fb]))
    families_indep = bool(gen_fams and ver_fams and gen_fams.isdisjoint(ver_fams))
    if not families_indep:
        blockers.append(
            f"Generator/verifier underlying family collision: {sorted(gen_fams & ver_fams)}."
        )

    l_info = tier_readiness.get("L", {})
    v_info = tier_readiness.get("V", {})
    verifier_pair_attested = bool(
        l_info.get("key_configured")
        and v_info.get("key_configured")
        and l_info.get("billing_verified")
        and v_info.get("billing_verified")
        and l_info.get("generation_capability_verified")
        and v_info.get("generation_capability_verified")
        and families_indep
    )

    return {
        "operator_attestation_key_status": guard._local_operator_key_status,
        "operator_attestation_key_error": guard._local_operator_key_error,
        "ledger_path": str(guard.ledger_path),
        "operator_attestation_valid_tiers": op_valid_tiers,
        "generation_capability_verified_tiers": cap_valid_tiers,
        "generator_verifier_families_independent": families_indep,
        "verifier_pair_attested": verifier_pair_attested,
        "tiers": tier_readiness,
        "blockers": blockers,
    }


def run_preflight(
    config: AppConfig,
    *,
    provider_mode: ProviderMode = "mock",
    max_live_calls: int | None = None,
    require_complete: bool = False,
    resume_run_id: str | None = None,
    check_clean_tree: bool = True,
    require_live_readiness: bool = False,
) -> dict[str, Any]:
    """Run 12Z preflight checks. NEVER creates a lock on failure."""
    errors: list[str] = []
    warnings: list[str] = []
    live_readiness = assess_live_readiness(config)

    m_path = manifest_path_for(config.project_root, provider_mode)
    if not m_path.exists():
        errors.append(f"Freeze manifest missing: {m_path.name}")

    if check_clean_tree:
        try:
            dirty = check_clean_performance_tree(config.project_root)
            if dirty:
                errors.append(f"Dirty performance-affecting files: {', '.join(dirty)}")
        except FreezeIntegrityError as exc:
            errors.append(f"Clean tree check failed: {exc}")

    # Check lock state
    l_path = lock_path_for(config.project_root, provider_mode)
    if l_path.exists():
        try:
            lock = json.loads(l_path.read_text(encoding="utf-8"))
            if not isinstance(lock, dict):
                raise ValueError(f"Expected JSON object, got {type(lock).__name__}")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"Test lock file unreadable or invalid JSON ({l_path.name}): {exc}")
        else:
            status = lock.get("status")
            if status == "completed" and provider_mode == "live":
                errors.append(
                    f"Completed LIVE final lock exists (run_id={lock.get('run_id')}); "
                    "cannot re-run."
                )
            elif status == "in_progress":
                if resume_run_id is None:
                    errors.append(
                        f"In-progress lock exists (run_id={lock.get('run_id')}); "
                        "pass --resume-final."
                    )
                elif resume_run_id != lock.get("run_id"):
                    errors.append(
                        f"Resume run_id mismatch: lock has {lock.get('run_id')}, "
                        f"got {resume_run_id}."
                    )

    from neuroroute.eval.dataset_builder import (
        compute_dataset_version_from_file,
        compute_test_group_hash,
    )

    dataset_path = config.project_root / "backend" / "data" / "eval" / "dataset.jsonl"
    meta_path = config.project_root / "backend" / "data" / "eval" / "dataset_meta.json"

    all_items = []
    recomputed_tgh: str | None = None
    recomputed_ds_ver: str | None = None
    recomputed_items_hash: str | None = None
    if not dataset_path.is_file():
        errors.append(f"Protected evaluation dataset missing: {dataset_path.name}")
    else:
        try:
            all_items = load_dataset(config.project_root, allow_build=False)
            recomputed_tgh = compute_test_group_hash(all_items)
            recomputed_ds_ver = compute_dataset_version_from_file(dataset_path)
            recomputed_items_hash = hashlib.sha256(
                "\n".join(it.model_dump_json() for it in all_items).encode("utf-8")
            ).hexdigest()[:32]
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            errors.append(f"Protected evaluation dataset unreadable or invalid: {exc}")

    dataset_meta: dict[str, Any] | None = None
    if not meta_path.is_file():
        errors.append(f"Protected dataset metadata missing: {meta_path.name}")
    else:
        try:
            loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_meta, dict):
                raise ValueError(f"Expected JSON object, got {type(loaded_meta).__name__}")
            dataset_meta = loaded_meta
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"dataset_meta.json unreadable or invalid JSON: {exc}")
        else:
            meta_ver = dataset_meta.get("dataset_version")
            if recomputed_ds_ver is not None and meta_ver != recomputed_ds_ver:
                errors.append(
                    "dataset_version mismatch vs dataset_meta.json: "
                    f"meta={meta_ver}, recomputed={recomputed_ds_ver}."
                )
            meta_tgh = dataset_meta.get("test_group_hash")
            if recomputed_tgh is not None and meta_tgh != recomputed_tgh:
                errors.append(
                    f"test_group_hash mismatch vs dataset_meta.json: "
                    f"meta={meta_tgh}, recomputed={recomputed_tgh}."
                )

    valid_manifest: FreezeManifest | None = None
    if m_path.exists():
        try:
            man_data = json.loads(m_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"Freeze manifest unreadable or invalid JSON ({m_path.name}): {exc}")
        else:
            valid_manifest, man_errors = validate_freeze_manifest(
                man_data,
                config=config,
                provider_mode=provider_mode,
                recomputed_test_group_hash=recomputed_tgh,
                recomputed_dataset_version=recomputed_ds_ver,
                dataset_meta=dataset_meta,
                check_clean_tree=check_clean_tree,
            )
            errors.extend(man_errors)

    test_items = [it for it in all_items if it.split == "test"]
    est = estimate_eval_calls(test_items, list(CORE_MODES))
    total_est = int(est["total_estimated_calls"])

    if max_live_calls is not None and max_live_calls < total_est:
        msg = (
            f"Deliberate cap max_live_calls={max_live_calls} < estimated {total_est} "
            "(expected partial completion)."
        )
        if require_complete:
            errors.append(f"--require-complete rejected cap: {msg}")
        else:
            warnings.append(msg)

    if provider_mode == "live" and live_readiness["blockers"]:
        if require_live_readiness:
            errors.extend(live_readiness["blockers"])
        else:
            warnings.extend(live_readiness["blockers"])

    valid_ok = valid_manifest is not None and not errors
    return {
        "ok": len(errors) == 0,
        "provider_mode": provider_mode,
        "errors": errors,
        "warnings": warnings,
        "estimated_calls": total_est,
        "lock_path": str(l_path),
        "manifest_hash": valid_manifest.manifest_hash if valid_ok else None,
        "dataset_version": valid_manifest.dataset_version if valid_ok else None,
        "test_group_hash": valid_manifest.test_group_hash if valid_ok else None,
        "items_snapshot_hash": recomputed_items_hash if valid_ok else None,
        "live_readiness": live_readiness,
    }


def acquire_test_lock(
    project_root: Path,
    *,
    provider_mode: ProviderMode,
    manifest_hash: str,
    resume_run_id: str | None = None,
) -> dict[str, Any]:
    """Create or resume a test-run lock atomically (only called AFTER preflight succeeds)."""
    l_path = lock_path_for(project_root, provider_mode)
    l_path.parent.mkdir(parents=True, exist_ok=True)
    if l_path.exists():
        existing = json.loads(l_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed" and provider_mode == "live":
            raise RuntimeError("Completed LIVE final test lock is immutable and cannot be re-run.")
        if existing.get("status") == "in_progress":
            if resume_run_id is None:
                raise RuntimeError(
                    f"In-progress lock exists (run_id={existing.get('run_id')}); "
                    "pass --resume-final."
                )
            if existing.get("run_id") != resume_run_id:
                raise RuntimeError(
                    f"Resume run_id mismatch: lock has {existing.get('run_id')}, "
                    f"got {resume_run_id}."
                )
            if existing.get("manifest_hash") != manifest_hash:
                raise RuntimeError(
                    f"Manifest hash mismatch on lock: lock={existing.get('manifest_hash')}, "
                    f"current={manifest_hash}."
                )
            return existing
    lock = {
        "run_id": resume_run_id or f"run_{uuid.uuid4().hex[:10]}",
        "provider_mode": provider_mode,
        "manifest_hash": manifest_hash,
        "status": "in_progress",
        "started_at": datetime.now(UTC).isoformat(),
        "completed_at": None,
    }
    atomic_write_json(l_path, lock)
    return lock


def complete_test_lock(project_root: Path, *, provider_mode: ProviderMode) -> dict[str, Any]:
    """Atomically mark an existing test-run lock as completed."""
    l_path = lock_path_for(project_root, provider_mode)
    lock = json.loads(l_path.read_text(encoding="utf-8"))
    lock["status"] = "completed"
    lock["completed_at"] = datetime.now(UTC).isoformat()
    atomic_write_json(l_path, lock)
    return lock


def validate_and_plan_resume_final(
    *,
    lock_path: Path,
    manifest_hash: str,
    resume_run_id: str,
    existing_records_path: Path | None,
    candidate_ids: list[str],
    preflight_ok: bool,
    is_final: bool,
) -> dict[str, Any]:
    """Validate --resume-final <run_id> against lock, manifest hash, preflight, and completed IDs.

    SPEC 12Z:
    - Cannot bypass --final or preflight protections.
    - Supplied run_id must match existing in-progress final lock.
    - Manifest hash must match the locked manifest_hash.
    - Existing completed record IDs are skipped (never duplicated).
    """
    if not is_final:
        raise ValueError("--resume-final requires --final (cannot bypass final-run protections).")
    if not preflight_ok:
        raise ValueError("--resume-final cannot bypass preflight checks.")
    if not lock_path.exists():
        raise ValueError(f"Final lock not found at {lock_path}; cannot resume.")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "in_progress":
        raise ValueError(
            f"Final lock status is '{lock.get('status')}'; only 'in_progress' locks can be resumed."
        )
    if lock.get("run_id") != resume_run_id:
        raise ValueError(
            f"Resume run_id mismatch: lock has '{lock.get('run_id')}', got '{resume_run_id}'."
        )
    if lock.get("manifest_hash") != manifest_hash:
        raise ValueError(
            f"Manifest hash mismatch: lock has '{lock.get('manifest_hash')}', "
            f"current manifest has '{manifest_hash}'."
        )

    completed_ids: set[str] = set()
    if existing_records_path and existing_records_path.exists():
        for line in existing_records_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("completed") is False:
                continue
            rid = rec.get("id") or rec.get("item_id")
            if rid:
                completed_ids.add(str(rid))

    remaining_ids = [cid for cid in candidate_ids if cid not in completed_ids]
    return {
        "run_id": resume_run_id,
        "manifest_hash": manifest_hash,
        "completed_ids": sorted(completed_ids),
        "remaining_ids": remaining_ids,
    }
