"""Verify README.md numbers match results/summary.json and required banners exist."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    readme_path = root / "README.md"
    summary_path = root / "results" / "summary.json"

    if not readme_path.exists():
        print("ERROR: README.md not found", file=sys.stderr)
        return 1
    if not summary_path.exists():
        print("ERROR: results/summary.json not found", file=sys.stderr)
        return 1

    readme = readme_path.read_text(encoding="utf-8")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    errors: list[str] = []

    if "MOCK SOFTWARE VERIFICATION ONLY" not in readme:
        errors.append("README.md is missing the MOCK SOFTWARE VERIFICATION ONLY banner")
    if "PENDING" not in readme:
        errors.append("README.md is missing the LIVE final-test PENDING status")

    modes = summary.get("modes", {})
    for mode_name in ("adaptive_cold", "fixed_max"):
        m = modes.get(mode_name)
        if not m:
            errors.append(f"results/summary.json missing mode '{mode_name}'")
            continue
        acc_val = m["behavioural_accuracy"]
        if isinstance(acc_val, dict):
            acc_val = acc_val["value"]
        acc_str = f"{acc_val:.3f}"
        cost_str = f"{m['mean_cost_units']:.3f}"
        lat_str = f"{m['mean_cache_neutral_latency_ms']:.1f}"
        for label, val in (
            ("behavioural_accuracy", acc_str),
            ("mean_cost_units", cost_str),
            ("mean_cache_neutral_latency_ms", lat_str),
        ):
            if val not in readme:
                errors.append(f"README.md missing {mode_name}.{label} = {val}")

    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    print("OK: README.md numbers and banners match results/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
