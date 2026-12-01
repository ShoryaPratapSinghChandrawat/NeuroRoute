"""Repeatable canonical Phase 2 verification script (actual pipeline execution)."""

from __future__ import annotations

import asyncio

from neuroroute.components.retriever import HybridRetriever
from neuroroute.core.config import load_config
from neuroroute.core.schemas import QueryRequest
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.router.policy import run_adaptive

CANONICAL_QUERIES = [
    "Hi! What is the capital of Japan?",
    "What is 18% of 2,450 plus 130?",
    "What is the refund window for the Zentara Pro plan?",
    "Compare the SLA of Zentara Pro and Edge and recommend one for a hospital",
    "which drug interaction risk should the hospital patient know about",
    "Can I take ibuprofen with warfarin?",
    "Write a Python function that merges overlapping intervals and explain its complexity",
]


async def main() -> int:
    cfg = load_config()
    reg = ProviderRegistry(cfg)
    ret = HybridRetriever(
        cfg.project_root / "backend" / "data" / "kb_docs",
        cfg.project_root / "backend" / "data" / "index",
        cfg.retrieval,
    )
    ret.load_or_build()

    print("=== NEUROROUTE PHASE 2 CANONICAL CHECKS ===")
    for idx, q in enumerate(CANONICAL_QUERIES, start=1):
        resp = await run_adaptive(QueryRequest(query=q, mode="adaptive"), cfg, reg, ret)
        est = resp.estimate
        gen = next(n for n in resp.plan.nodes if n.type == "generate")
        nodes_str = [f"{n.id}:{n.type}({n.component})<-{n.depends_on}" for n in resp.plan.nodes]
        ret_used = any(n.type == "retrieve" for n in resp.plan.nodes)
        print(f"\n[{idx}] Query: {q}")
        print(f"    Risk            : {est.risk if est else 'n/a'}")
        print(f"    Start Tier      : {gen.params.get('tier')}")
        print(f"    Planned Nodes   : {nodes_str}")
        print(f"    Retrieval Used  : {ret_used}")
        print(f"    Signals         : {resp.confidence_report.signals}")
        print(f"    Verification    : {resp.verification_status}")
        print(f"    Evidence Class  : {resp.evidence_class}")
        print(f"    Escalations     : {len(resp.escalations)}")
        print(
            f"    Decision        : {resp.confidence_report.decision} | "
            f"abstained={resp.abstained} | abstention_reason={resp.abstention_reason}"
        )
        print(f"    Reason          : {resp.confidence_report.reason}")

        if "refund window for the Zentara Pro" in q:
            print("    --- Refund Query Full Trace ---")
            for n in resp.trace:
                print(
                    f"      {n.node_id:<8} type={n.type:<16} comp={n.component:<22} "
                    f"status={n.status:<5} tok_in={n.tokens_in:<4} tok_out={n.tokens_out:<4} "
                    f"cu={n.cost_units:.4f} orig_ms={n.original_inference_latency_ms:.2f}"
                )
            print(
                f"      Totals: cu={resp.totals.relative_cost_units:.4f}, "
                f"n_model_calls={resp.totals.n_model_calls}, "
                f"accum_ms={resp.totals.accumulated_attempt_latency_ms:.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
