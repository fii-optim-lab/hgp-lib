import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "benchmarks"
RESULTS_DIR = BENCHMARK_DIR / "results"


def add_identity_arguments(parser: argparse.ArgumentParser) -> None:
    """The ``--machine``, ``--version`` and ``--name`` arguments of a saved run."""
    parser.add_argument("--machine", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--name")


def run_benchmarks(
    pytest_args: list[str], results_dir: Path, args: argparse.Namespace
) -> tuple[Path, dict]:
    """
    Run pytest-benchmark with ``pytest_args`` and save the results as
    ``<machine>-<version>[-<name>].json`` in ``results_dir``, with the identity of the
    run stored under ``hgp_benchmark``.

    Returns:
        tuple[Path, dict]: The JSON file and its content.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    parts = [args.machine, args.version]
    if args.name:
        parts.append(args.name)
    output = results_dir / f"{'-'.join(parts)}.json"

    command = [
        sys.executable,
        "-m",
        "pytest",
        *pytest_args,
        "-o",
        "addopts=",
        "--benchmark-only",
        f"--benchmark-json={output}",
    ]
    print("Running:", " ".join(map(str, command)))
    subprocess.run(command, cwd=ROOT, check=True)

    payload = json.loads(output.read_text())
    payload["hgp_benchmark"] = {
        "machine": args.machine,
        "version": args.version,
        "name": args.name,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved benchmark results to {output}")
    return output, payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--fast", action="store_true")
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--scenario")

    add_identity_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pytest_args = [
        str(BENCHMARK_DIR),
        # Backend option comparisons have their own runner, benchmark_backends.py.
        f"--ignore={BENCHMARK_DIR / 'backends'}",
    ]
    if args.fast:
        pytest_args += ["-m", "fast"]
    elif args.scenario:
        pytest_args += ["--hgp-scenario", args.scenario]
    run_benchmarks(pytest_args, RESULTS_DIR, args)


if __name__ == "__main__":
    main()
