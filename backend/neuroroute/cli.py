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
from neuroroute.providers.registry import ProviderRegistry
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
    registry = ProviderRegistry(cfg)
    info = asyncio.run(registry.health_models(query_live=args.models))
    print(f"Provider mode : {info['provider_mode']} (mock_active={info['mock_active']})")
    print(f"Artifact      : {info['artifact_status']}")
    print(f"Indep. Verif. : {info['independent_verifier_available']}")
    print("Providers:")
    for name, status in info["providers"].items():
        print(f"  - {name:8s}: {status}")
    if args.models:
        print("\nConfigured Models:")
        print(
            f"{'Tier':<5} {'Provider':<8} {'Model ID':<26} {'Family':<10} "
            f"{'Billing':<9} {'Key':<5} {'Blocked':<7} {'Capabilities'}"
        )
        print("-" * 88)
        for m in info["models"]:
            caps = ",".join(m["capabilities"])
            print(
                f"{m['tier']:<5} {m['provider']:<8} {m['model_id']:<26} "
                f"{m['family']:<10} {m['billing']:<9} {str(m['key_configured']):<5} "
                f"{str(m['blocked_by_billing_policy']):<7} {caps}"
            )
        if info["warnings"]:
            print("\nWarnings:")
            for w in info["warnings"]:
                print(f"  [!] {w}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    cfg = load_config()
    registry = ProviderRegistry(cfg)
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
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
