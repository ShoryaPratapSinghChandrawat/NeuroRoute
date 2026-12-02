"""Canonical NeuroRoute CLI (Section 10, Phase 1 Task 10).

Phase 1 commands: setup, test, dev, ask, kb-index, health, show-run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys

import uvicorn

from neuroroute.baselines.fixed import run_fixed_pipeline
from neuroroute.baselines.static_rules import run_static_rules
from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.core.schemas import QueryRequest
from neuroroute.providers.registry import ProviderRegistry, runtime_spend_ledger_path
from neuroroute.router.policy import run_adaptive
from neuroroute.storage.db import RunStore


def _cmd_setup(_args: argparse.Namespace) -> int:
    cfg = load_config()
    setup_script = cfg.project_root / "scripts" / "setup.py"
    return subprocess.run([sys.executable, str(setup_script)], check=False).returncode


def _cmd_test(args: argparse.Namespace) -> int:
    cfg = load_config()
    cmd = [sys.executable, "-m", "pytest", *args.pytest_args]
    return subprocess.run(cmd, cwd=str(cfg.project_root), check=False).returncode


def _cmd_dev(args: argparse.Namespace) -> int:
    uvicorn.run(
        "neuroroute.main:app",
        host=args.host,
        port=args.port,
        reload=False,
    )
    return 0


def _cmd_kb_index(_args: argparse.Namespace) -> int:
    cfg = load_config()
    retriever = HybridRetriever(
        kb_dir=cfg.project_root / "backend" / "data" / "kb_docs",
        index_dir=cfg.project_root / "backend" / "data" / "index",
        config=cfg.retrieval,
    )
    meta = retriever.build_index()
    print(json.dumps(meta, indent=2))
    return 0


def _cmd_health(args: argparse.Namespace) -> int:
    cfg = load_config()
    registry = ProviderRegistry(cfg, spend_ledger_path=runtime_spend_ledger_path(cfg))
    info = asyncio.run(registry.health_models(query_live=args.models))
    vs = info.get("verifier_status", {})
    print(f"Provider mode : {info['provider_mode']} (mock_active={info['mock_active']})")
    print(f"Artifact      : {info['artifact_status']}")
    print(
        f"Indep. Verif. : {info['independent_verifier_available']} "
        f"(simulated={vs.get('simulated_verifier_available')}, "
        f"live={vs.get('live_independent_verifier_available')}, "
        f"list_ok={vs.get('model_list_probe_success')}, "
        f"gen_cap={vs.get('generation_capability_status')}, "
        f"probe_ok={vs.get('operational_probe_success')}, "
        f"expired={vs.get('operational_probe_expired')}, "
        f"access={vs.get('model_accessibility_status')}, "
        f"op_key={vs.get('operator_attestation_key_status')}, "
        f"op_free={vs.get('operator_attested_free')}, "
        f"billing_verified={vs.get('billing_verified')}, "
        f"prov_billing_verified={vs.get('provider_billing_independently_verified')}, "
        f"billing_ok={vs.get('billing_policy_eligible')})"
    )
    print("Providers:")
    for name, status in info["providers"].items():
        print(f"  - {name:8s}: {status}")
    if args.models:
        print("\nConfigured Models:")
        print(
            f"{'Tier':<5} {'Provider':<8} {'Model ID':<26} {'Family':<10} "
            f"{'Billing':<9} {'Class':<22} {'Key':<5} {'Blocked':<7} {'Account':<20} "
            f"{'Capabilities'}"
        )
        print("-" * 131)
        for m in info["models"]:
            caps = ",".join(m["capabilities"])
            acct = m.get("account_status", "UNCHECKED")
            b_cls = m.get("billing_classification", "unverified")
            print(
                f"{m['tier']:<5} {m['provider']:<8} {m['model_id']:<26} "
                f"{m['family']:<10} {m['billing']:<9} {b_cls:<22} "
                f"{str(m['key_configured']):<5} "
                f"{str(m['blocked_by_billing_policy']):<7} {acct:<20} {caps}"
            )
        if info.get("account_models"):
            print("\nAccount Returned Models:")
            for prov_name, ids in info["account_models"].items():
                joined = ", ".join(ids) if ids else "(none returned)"
                print(f"  - {prov_name} ({len(ids)}): {joined}")
        if info["warnings"]:
            print("\nWarnings:")
            for w in info["warnings"]:
                print(f"  [!] {w}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    cfg = load_config()
    registry = ProviderRegistry(cfg, spend_ledger_path=runtime_spend_ledger_path(cfg))
    retriever = HybridRetriever(
        kb_dir=cfg.project_root / "backend" / "data" / "kb_docs",
        index_dir=cfg.project_root / "backend" / "data" / "index",
        config=cfg.retrieval,
    )
    store = RunStore(cfg.project_root / "backend" / "data" / "neuroroute.db")

    req = QueryRequest(query=args.query, mode=args.mode)
    if args.mode == "adaptive":
        resp = asyncio.run(run_adaptive(req, cfg, registry, retriever, store=store))
    elif args.mode == "static_rules":
        resp = asyncio.run(run_static_rules(req, cfg, registry, retriever, store=store))
    else:
        resp = asyncio.run(run_fixed_pipeline(req, cfg, registry, retriever, store=store))

    print(f"Request ID    : {resp.request_id}")
    print(f"Mode          : {resp.mode} | Provider Mode: {resp.provider_mode}")
    print(f"Verification  : {resp.verification_status}")
    print(f"Est. Score    : {resp.estimated_correctness_score}")
    print(f"\nAnswer:\n{resp.answer}\n")
    print("Node Trace:")
    print(
        f"{'Node':<8} {'Type':<10} {'Component':<22} {'Status':<7} "
        f"{'Tok In':>7} {'Tok Out':>7} {'CU':>9} {'Orig ms':>9} {'Wall ms':>9}"
    )
    print("-" * 96)
    for n in resp.trace:
        print(
            f"{n.node_id:<8} {n.type:<10} {n.component:<22} {n.status:<7} "
            f"{n.tokens_in:>7} {n.tokens_out:>7} {n.cost_units:>9.4f} "
            f"{n.original_inference_latency_ms:>9.2f} {n.node_wall_clock_ms:>9.2f}"
        )
    t = resp.totals
    print("\nTotals:")
    print(f"  Tokens In / Out              : {t.tokens_in} / {t.tokens_out}")
    print(f"  Relative Cost Units (CU)     : {t.relative_cost_units:.6f}")
    print(f"  Avoided Cost Units (Cache)   : {t.avoided_cost_units:.6f}")
    print(f"  Request Wall-Clock Latency   : {t.request_wall_clock_ms:.2f} ms")
    print(f"  Accumulated Attempt Latency  : {t.accumulated_attempt_latency_ms:.2f} ms")
    print(f"  Model Calls / Cache Hits     : {t.n_model_calls} / {t.cache_hits}")
    return 0


def _cmd_show_run(args: argparse.Namespace) -> int:
    cfg = load_config()
    store = RunStore(cfg.project_root / "backend" / "data" / "neuroroute.db")
    run = store.get_run(args.request_id)
    if run is None:
        print(f"Run '{args.request_id}' not found.", file=sys.stderr)
        return 1
    print(json.dumps(run, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from neuroroute.eval.dataset_builder import load_dataset
    from neuroroute.eval.oracle import run_oracle
    from neuroroute.eval.report import generate_report
    from neuroroute.eval.retrieval_cal import calibrate_retrieval
    from neuroroute.eval.run_eval import run_full_validation_eval

    cfg = load_config()
    reg = ProviderRegistry(cfg, spend_ledger_path=runtime_spend_ledger_path(cfg))
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()
    provider_mode = "live" if args.live else "mock"

    if args.resume_final and (args.split != "test" or not args.final):
        print("ERROR: --resume-final requires --split test --final.")
        return 2

    if args.split == "test" and not args.final:
        print("ERROR: split=test requires --final (and is reserved for Phase 4).")
        return 2

    if args.split == "test" and args.final:
        from neuroroute.eval.preflight import LockContentionError
        from neuroroute.eval.run_eval import run_final_test_eval

        try:
            res = asyncio.run(
                run_final_test_eval(
                    cfg,
                    reg,
                    ret,
                    provider_mode=provider_mode,
                    dry_run=args.dry_run,
                    max_live_calls=args.max_live_calls,
                    require_complete=args.require_complete,
                    resume_run_id=args.resume_final,
                )
            )
        except LockContentionError as exc:
            print(json.dumps({"error": "lock_contention", "message": str(exc)}, indent=2))
            return 2
        if res.get("status") == "PREFLIGHT_FAILED":
            print(
                json.dumps(
                    {"error": "preflight_failed", "preflight": res["preflight"]},
                    indent=2,
                )
            )
            return 2
        print(json.dumps(res, indent=2))
        return 0

    if args.dry_run:
        res = asyncio.run(
            run_full_validation_eval(cfg, reg, ret, provider_mode=provider_mode, dry_run=True)
        )
        print(json.dumps(res, indent=2))
        return 0

    items = load_dataset(cfg.project_root)
    meta_path = cfg.project_root / "backend" / "data" / "eval" / "dataset_meta.json"
    ver = (
        json.loads(meta_path.read_text(encoding="utf-8")).get("dataset_version", "unknown")
        if meta_path.exists()
        else "unknown"
    )
    train_it = [it for it in items if it.split == "train"]
    val_it = [it for it in items if it.split == "val"]
    cal = calibrate_retrieval(cfg, train_it, val_it, write_config=True)
    cfg = load_config()  # reload calibrated retrieval.yaml
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()
    ora = asyncio.run(
        run_oracle(
            cfg,
            reg,
            ret,
            provider_mode=provider_mode,
            max_live_calls=args.max_live_calls,
        )
    )
    ev = asyncio.run(
        run_full_validation_eval(
            cfg,
            reg,
            ret,
            provider_mode=provider_mode,
            max_live_calls=args.max_live_calls,
        )
    )
    rep = generate_report(cfg.project_root, provider_mode=provider_mode, split="val")
    print(
        json.dumps(
            {
                "dataset_version": ver,
                "retrieval_calibration": cal,
                "oracle": ora,
                "tuning": ev["tuning"],
                "modes": ev["modes"],
                "charts": rep["charts"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from neuroroute.eval.report import generate_report

    cfg = load_config()
    provider_mode = "live" if args.live else "mock"
    rep = generate_report(cfg.project_root, provider_mode=provider_mode, split=args.split)
    print(json.dumps({"banner": rep["banner"], "charts": rep["charts"]}, indent=2))
    return 0


def _cmd_label_import(args: argparse.Namespace) -> int:
    from pathlib import Path

    from neuroroute.eval.graders import import_reviewed_labels

    n = import_reviewed_labels(Path(args.csv), Path(args.oracle))
    print(f"Upgraded {n} records to human_verified.")
    return 0


def _cmd_freeze(args: argparse.Namespace) -> int:
    from neuroroute.eval.freeze import create_freeze_manifest

    cfg = load_config()
    res = create_freeze_manifest(cfg, mock=not args.live)
    print(json.dumps({"path": res["path"], "manifest_hash": res["manifest"]["manifest_hash"]}))
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    from neuroroute.eval.preflight import run_preflight

    cfg = load_config()
    res = run_preflight(
        cfg,
        provider_mode="live" if args.live else "mock",
        max_live_calls=args.max_live_calls,
        require_complete=args.require_complete,
        resume_run_id=args.resume_final,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


def _cmd_smoke(args: argparse.Namespace) -> int:
    from neuroroute.eval.smoke import run_smoke_test

    cfg = load_config()
    reg = ProviderRegistry(cfg, spend_ledger_path=runtime_spend_ledger_path(cfg))
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    if not args.dry_run:
        ret.load_or_build()
    res = asyncio.run(
        run_smoke_test(
            cfg,
            reg,
            ret,
            dry_run=args.dry_run,
            max_live_calls=args.max_live_calls,
        )
    )
    print(json.dumps(res, indent=2))
    return (
        1
        if res.get("status") in ("FAILED_MODEL_AVAILABILITY", "FAILED_ATTESTATION_KEY")
        else 0
    )


def _cmd_attest(args: argparse.Namespace) -> int:
    from neuroroute.providers.base import attest_free_billing_for_tier

    if args.attest_target != "billing":
        print(f"ERROR: Unsupported attest subcommand {args.attest_target!r}.", file=sys.stderr)
        return 2
    if not args.free:
        print(
            "ERROR: Only `--free` operator attestations are supported in this release "
            "(paid_dispatch_not_supported).",
            file=sys.stderr,
        )
        return 2

    cfg = load_config()
    reg = ProviderRegistry(cfg, spend_ledger_path=runtime_spend_ledger_path(cfg))
    try:
        att = attest_free_billing_for_tier(
            cfg,
            reg.spend_guard,
            tier=args.tier,
            rpm=args.rpm,
            rpd=args.rpd,
            tpm=args.tpm,
            source_note=args.source,
            ttl_s=args.ttl_s,
            provider_override=args.provider,
            model_override=args.model_id,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Tier           : {att.tier}")
    print(f"Provider       : {att.provider}")
    print(f"Model ID       : {att.model_id}")
    print(f"Classification : {att.billing_classification} (not provider-certified)")
    print(
        f"Quotas         : rpm={att.free_rpm_limit}, "
        f"rpd={att.free_rpd_limit}, tpm={att.free_tpm_limit}"
    )
    print(f"Source Note    : {att.source_note}")
    print(f"Expiry         : {att.expires_at.isoformat()}")
    print(f"Key ID         : {att.key_id}")
    print(f"Attestation ID : {att.attestation_id}")
    print(f"Ledger DB      : {reg.spend_guard.ledger_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m neuroroute.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="Create venv, install requirements, and init .env")

    p_test = sub.add_parser("test", help="Run pytest suite")
    p_test.add_argument("pytest_args", nargs=argparse.REMAINDER)

    p_dev = sub.add_parser("dev", help="Start FastAPI backend server")
    p_dev.add_argument("--host", default="0.0.0.0")
    p_dev.add_argument("--port", type=int, default=8000)

    sub.add_parser("kb-index", help="Build and persist the Zentara KB hybrid index")

    p_health = sub.add_parser("health", help="Show provider and model health")
    p_health.add_argument("--models", action="store_true", help="Show per-model billing & status")

    p_ask = sub.add_parser("ask", help="Run a query through a fixed pipeline")
    p_ask.add_argument("query", type=str)
    p_ask.add_argument(
        "--mode",
        default="adaptive",
        choices=[
            "adaptive",
            "fixed_small",
            "fixed_medium",
            "fixed_large",
            "fixed_max",
            "static_rules",
        ],
    )

    p_show = sub.add_parser("show-run", help="Display a stored run by request_id")
    p_show.add_argument("request_id", type=str)

    p_eval = sub.add_parser("eval", help="Run Phase 3A evaluation pipeline")
    p_eval.add_argument("--split", default="val", choices=["val", "test"])
    p_eval.add_argument("--mock", action="store_true", default=True)
    p_eval.add_argument("--live", action="store_true", default=False)
    p_eval.add_argument("--dry-run", action="store_true", default=False)
    p_eval.add_argument("--final", action="store_true", default=False)
    p_eval.add_argument("--require-complete", action="store_true", default=False)
    p_eval.add_argument("--max-live-calls", type=int, default=None)
    p_eval.add_argument("--resume-final", type=str, default=None)

    p_rep = sub.add_parser("report", help="Generate summary.json, tables.md, and charts")
    p_rep.add_argument("--split", default="val", choices=["val", "test"])
    p_rep.add_argument("--live", action="store_true", default=False)

    p_li = sub.add_parser("label-import", help="Import reviewed spot_check.csv labels")
    p_li.add_argument("--csv", required=True)
    p_li.add_argument("--oracle", required=True)

    p_fr = sub.add_parser("freeze", help="Create freeze manifest (mock_dev by default)")
    p_fr.add_argument("--live", action="store_true", default=False)

    p_pf = sub.add_parser("preflight", help="Run final-test preflight checks")
    p_pf.add_argument("--live", action="store_true", default=False)
    p_pf.add_argument("--max-live-calls", type=int, default=None)
    p_pf.add_argument("--require-complete", action="store_true", default=False)
    p_pf.add_argument("--resume-final", type=str, default=None)

    p_smoke = sub.add_parser(
        "smoke", help="Run extended live smoke test (supports --dry-run and --max-live-calls)"
    )
    p_smoke.add_argument("--dry-run", action="store_true", default=False)
    p_smoke.add_argument("--max-live-calls", type=int, default=None)

    p_attest = sub.add_parser("attest", help="Record signed local operator attestations")
    attest_sub = p_attest.add_subparsers(dest="attest_target", required=True)
    p_att_bill = attest_sub.add_parser(
        "billing", help="Record an operator_attested_free billing attestation for a tier"
    )
    p_att_bill.add_argument(
        "--tier", required=True, choices=["S", "M", "L", "V", "VIS"], help="Target model tier"
    )
    p_att_bill.add_argument(
        "--free", action="store_true", default=False, help="Certify free-tier status only"
    )
    p_att_bill.add_argument("--rpm", type=int, required=True, help="Requests per minute quota")
    p_att_bill.add_argument("--rpd", type=int, required=True, help="Requests per day quota")
    p_att_bill.add_argument("--tpm", type=int, required=True, help="Tokens per minute quota")
    p_att_bill.add_argument(
        "--source", type=str, required=True, help="Where operator verified free billing"
    )
    p_att_bill.add_argument("--ttl-s", type=int, default=None, help="Attestation TTL in seconds")
    p_att_bill.add_argument("--provider", type=str, default=None, help="Expected provider check")
    p_att_bill.add_argument("--model-id", type=str, default=None, help="Expected model ID check")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "setup": _cmd_setup,
        "test": _cmd_test,
        "dev": _cmd_dev,
        "kb-index": _cmd_kb_index,
        "health": _cmd_health,
        "ask": _cmd_ask,
        "show-run": _cmd_show_run,
        "eval": _cmd_eval,
        "report": _cmd_report,
        "label-import": _cmd_label_import,
        "freeze": _cmd_freeze,
        "preflight": _cmd_preflight,
        "smoke": _cmd_smoke,
        "attest": _cmd_attest,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
