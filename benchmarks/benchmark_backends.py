"""
Benchmark every option combination of every evaluation backend, on one version.

Runs the scenarios in ``benchmarks/backends`` and saves, under
``benchmarks/results/backends``:

- ``<machine>-<version>[-<name>].json``: the pytest-benchmark results.
- ``<machine>-<version>[-<name>].md``: a report ranking the combinations.
"""

import argparse
import statistics
from collections import Counter, defaultdict

from benchmark import BENCHMARK_DIR, add_identity_arguments, run_benchmarks
from compare_results import format_duration, natural_key

SUITE_DIR = BENCHMARK_DIR / "backends"
RESULTS_DIR = BENCHMARK_DIR / "results" / "backends"


def load_rows(payload: dict) -> dict[str, list[dict]]:
    """Group the median time and result of each backend by scenario."""
    scenarios = defaultdict(list)
    for benchmark in payload["benchmarks"]:
        info = benchmark["extra_info"]
        scenarios[info["scenario_id"]].append(
            {
                "backend": info["backend"],
                "is_default": info.get("is_default", False),
                "time": float(benchmark["stats"]["median"]),
                "result": info.get("test_score"),
            }
        )
    return scenarios


def backend_name(row: dict) -> str:
    return f"{row['backend']} (default)" if row["is_default"] else row["backend"]


def build_summary(scenarios: dict[str, list[dict]]) -> list[str]:
    """Rank backends by the geometric mean of their time relative to the fastest."""
    relative = defaultdict(list)
    fastest_in = Counter()
    names = {}
    for rows in scenarios.values():
        fastest = min(row["time"] for row in rows)
        fastest_in[min(rows, key=lambda row: row["time"])["backend"]] += 1
        for row in rows:
            relative[row["backend"]].append(row["time"] / fastest)
            names[row["backend"]] = backend_name(row)

    ranking = sorted(
        relative, key=lambda backend: statistics.geometric_mean(relative[backend])
    )
    lines = [
        "| Rank | Backend | Time vs fastest (geometric mean) | Worst scenario | Fastest in |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for rank, backend in enumerate(ranking, start=1):
        lines.append(
            f"| {rank} | `{names[backend]}` "
            f"| x{statistics.geometric_mean(relative[backend]):.2f} "
            f"| x{max(relative[backend]):.2f} "
            f"| {fastest_in[backend]} / {len(scenarios)} |"
        )
    return lines


def build_scenario_table(rows: list[dict]) -> list[str]:
    rows = sorted(rows, key=lambda row: row["time"])
    fastest = rows[0]["time"]
    lines = [
        "| Backend | Time | vs fastest | Result |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        result = "-" if row["result"] is None else f"{row['result']:.6f}"
        lines.append(
            f"| `{backend_name(row)}` | {format_duration(row['time'])} "
            f"| x{row['time'] / fastest:.2f} | {result} |"
        )
    return lines


def build_report(payload: dict) -> str:
    metadata = payload["hgp_benchmark"]
    scenarios = load_rows(payload)
    title = f"# hgp-lib backend report: {metadata['machine']}, {metadata['version']}"
    if metadata.get("name"):
        title += f", {metadata['name']}"

    lines = [
        title,
        "",
        "Times are medians. Each scenario's result must be the same for every backend.",
        "",
        "## Summary",
        "",
        *build_summary(scenarios),
    ]

    differing = [
        scenario
        for scenario, rows in scenarios.items()
        if len({row["result"] for row in rows}) > 1
    ]
    if differing:
        lines.extend(["", "**Results differ between backends in:**", ""])
        lines.extend(
            f"- `{scenario}`" for scenario in sorted(differing, key=natural_key)
        )

    for scenario in sorted(scenarios, key=natural_key):
        lines.extend(
            ["", f"## {scenario}", "", *build_scenario_table(scenarios[scenario])]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    add_identity_arguments(parser)
    args = parser.parse_args()
    output, payload = run_benchmarks([str(SUITE_DIR)], RESULTS_DIR, args)
    report = output.with_suffix(".md")
    report.write_text(build_report(payload), encoding="utf-8")
    print(f"Saved report to {report}")


if __name__ == "__main__":
    main()
