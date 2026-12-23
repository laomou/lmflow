#!/usr/bin/env python3
"""Compare two LMFlow benchmark JSON reports.

Usage:
    python lmflow/benchmarks/compare_reports.py baseline.json candidate.json
    python lmflow/benchmarks/compare_reports.py baseline.json candidate.json \
        --fail-on-regression --min-regression-percent 5.0 --mad-multiplier 5.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

# Metric polarity: True means higher values are better; False means lower is better.
_HIGHER_IS_BETTER: dict[str, bool] = {
    "packets_per_second": True,
    "nanoseconds_per_packet": False,
    "mib_per_second": True,
}


def load_report(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("results"), list):
        raise ValueError(f"{path}: expected an object with a results array")
    return value


def _mad_percent(item: dict[str, Any], field: str, center: float) -> float:
    if center == 0.0:
        return 0.0
    dispersion = item.get("dispersion")
    if not isinstance(dispersion, dict):
        return 0.0
    stats = dispersion.get(field)
    if not isinstance(stats, dict):
        return 0.0
    mad = stats.get("median_absolute_deviation")
    if not isinstance(mad, (int, float)) or isinstance(mad, bool):
        return 0.0
    return abs(float(mad)) * 100.0 / abs(center)


def compare(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    min_regression_percent: float | None = None,
    mad_multiplier: float = 5.0,
    metrics: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    before = {item["name"]: item for item in baseline["results"]}
    after = {item["name"]: item for item in candidate["results"]}
    rows: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    checked_metrics = set(metrics) if metrics is not None else set(_HIGHER_IS_BETTER)
    thresholding = min_regression_percent is not None

    for name in sorted(set(before) | set(after)):
        old = before.get(name)
        new = after.get(name)
        row: dict[str, Any] = {"name": name}
        if old is None:
            row["status"] = "added"
        elif new is None:
            row["status"] = "removed"
        else:
            row["status"] = "changed"
            for field in ("packets_per_second", "nanoseconds_per_packet", "mib_per_second"):
                if field not in old or field not in new:
                    continue
                old_value = float(old[field])
                new_value = float(new[field])
                delta_pct = (
                    (new_value - old_value) * 100.0 / old_value if old_value else None
                )
                row[f"{field}_baseline"] = old_value
                row[f"{field}_candidate"] = new_value
                row[f"{field}_delta_percent"] = delta_pct
                if thresholding and field in checked_metrics and delta_pct is not None:
                    base_mad_pct = _mad_percent(old, field, old_value)
                    cand_mad_pct = _mad_percent(new, field, new_value)
                    noise_floor = mad_multiplier * max(base_mad_pct, cand_mad_pct)
                    effective_threshold = max(float(min_regression_percent), noise_floor)
                    higher_better = _HIGHER_IS_BETTER[field]
                    regressed = (
                        delta_pct < -effective_threshold
                        if higher_better
                        else delta_pct > effective_threshold
                    )
                    row[f"{field}_threshold_percent"] = round(effective_threshold, 4)
                    row[f"{field}_regressed"] = regressed
                    if regressed:
                        regressions.append({
                            "name": name,
                            "metric": field,
                            "baseline": old_value,
                            "candidate": new_value,
                            "delta_percent": round(delta_pct, 4),
                            "threshold_percent": round(effective_threshold, 4),
                            "baseline_mad_percent": round(base_mad_pct, 4),
                            "candidate_mad_percent": round(cand_mad_pct, 4),
                        })
        rows.append(row)

    output: dict[str, Any] = {
        "baseline_language": baseline.get("language"),
        "candidate_language": candidate.get("language"),
        "results": rows,
    }
    if thresholding:
        output["regression_policy"] = {
            "min_regression_percent": float(min_regression_percent),
            "mad_multiplier": float(mad_multiplier),
            "metrics": sorted(checked_metrics),
        }
        output["regressions"] = regressions
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero if any checked metric regresses beyond the noise-calibrated threshold.",
    )
    parser.add_argument(
        "--min-regression-percent",
        type=float,
        default=None,
        help="Minimum regression percentage floor (default: 5.0 when --fail-on-regression is set).",
    )
    parser.add_argument(
        "--mad-multiplier",
        type=float,
        default=5.0,
        help="Multiplier applied to max(baseline_mad_pct, candidate_mad_pct) from repeat_benchmark.py (default: 5.0, ~3.4 sigma).",
    )
    parser.add_argument(
        "--metric",
        action="append",
        choices=sorted(_HIGHER_IS_BETTER),
        help="Limit regression checks to one or more specific metrics (repeatable).",
    )
    args = parser.parse_args()

    min_pct = args.min_regression_percent
    if args.fail_on_regression and min_pct is None:
        min_pct = 5.0

    report = compare(
        load_report(args.baseline),
        load_report(args.candidate),
        min_regression_percent=min_pct,
        mad_multiplier=args.mad_multiplier,
        metrics=tuple(args.metric) if args.metric else None,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.fail_on_regression and report.get("regressions"):
        sys.exit(1)


if __name__ == "__main__":
    main()
