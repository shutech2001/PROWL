import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import repeat
from pathlib import Path

from experiments import elaia as trial
from experiments import results
from experiments import simulation as sim

ROOT = Path(__file__).resolve().parents[1]


def simulation_groups() -> list[list[sim.Config]]:
    groups: dict[str, list[sim.Config]] = {}
    for config in sim.enumerate_jobs():
        key = config["config_id"]
        if config["rho"] == 0:
            # With zero uncertainty both envelopes vanish for either omega.
            key = f"{config['design']}_{config['scenario']}_{config['n_total']}"
        groups.setdefault(key, []).append(config)
    return list(groups.values())


def _checkpoint_path(directory: Path) -> Path:
    # Resume only when the simulation code and the numerical stack match.
    fingerprint = hashlib.sha256(sys.version.encode())
    for package in ("numpy", "scipy", "scikit-learn"):
        fingerprint.update(version(package).encode())
    for file in [
        *sorted((ROOT / "prowl").glob("*.py")),
        ROOT / "experiments" / "simulation.py",
        ROOT / "experiments" / "results.py",
        Path(__file__),
    ]:
        fingerprint.update(file.read_bytes())
    return directory / f".simulation-{fingerprint.hexdigest()[:16]}.json"


def run_simulation(directory: Path, pool: ProcessPoolExecutor) -> None:
    groups = simulation_groups()
    checkpoint = _checkpoint_path(directory)
    tables: results.Tables = {}
    completed = 0
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        completed, tables = saved["completed"], saved["tables"]
    for i, group in enumerate(groups[completed:], start=completed + 1):
        print(f"[{i}/{len(groups)}] {group[0]['config_id']}", flush=True)
        records = pool.map(
            sim.run_job, repeat(group[0]), range(1, sim.N_REPLICATIONS + 1)
        )
        for name, rows in results.simulation_tables(group, list(records)).items():
            tables.setdefault(name, []).extend(rows)
        tmp = checkpoint.with_suffix(".tmp")
        tmp.write_text(json.dumps({"completed": i, "tables": tables}, allow_nan=False))
        tmp.replace(checkpoint)

    for name, rows in tables.items():
        if name == "simulation_results.csv":
            rows.sort(
                key=lambda row: (str(row["scenario"]) == "circular", str(row["omega"]))
            )
        else:
            rows.sort(key=lambda row: str(row["config_id"]))
    results.write_tables(directory, tables)
    checkpoint.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the simulation and ELAIA-1 tables for PROWL."
    )
    parser.add_argument(
        "--experiment", choices=("all", "simulation", "elaia"), default="all"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    # All fits run in spawned workers that inherit these limits before loading NumPy.
    for key in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        if args.experiment in ("all", "elaia"):
            print("Running ELAIA-1", flush=True)
            result = pool.submit(trial.run_job).result()
            results.write_tables(args.output, results.clinical_tables(result))
        if args.experiment in ("all", "simulation"):
            run_simulation(args.output, pool)


if __name__ == "__main__":
    main()
