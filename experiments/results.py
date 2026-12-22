import csv
from collections import defaultdict
from collections.abc import Iterable
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from experiments import elaia as trial
from experiments import simulation as sim
from prowl.learners import COMPARATORS, REWARDS

type Row = dict[str, object]
type Tables = dict[str, list[Row]]

LEARNERS = tuple(f"{name}({reward})" for reward in REWARDS for name in COMPARATORS)
SELECTIONS = (
    sim.METHOD_LOWER,
    sim.METHOD_RECORDED,
    sim.METHOD_DETERMINISTIC,
    sim.METHOD_RANDOMIZED,
)
PLOT_METHODS = (
    sim.METHOD_DETERMINISTIC,
    sim.METHOD_RANDOMIZED,
    sim.METHOD_LOWER,
    sim.METHOD_RECORDED,
    "OWL(R)",
    "OWL(lower)",
)


def write_tables(directory: Path, tables: Tables) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        path = directory / name
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)


def _summary(name: str, observations: Iterable[float]) -> dict[str, float]:
    values = np.fromiter(observations, dtype=float)
    return {
        f"{name}_mean": float(values.mean()),
        f"{name}_mcse": float(values.std(ddof=1) / sqrt(len(values))),
    }


def _comparisons(design: str) -> Iterable[tuple[str, str, str]]:
    prowl = sim.METHOD_DETERMINISTIC
    if design == "main":
        for learner in LEARNERS:
            yield "full_sample", prowl, f"Full-sample {learner}"
        yield "uniform_prior", prowl + " (uniform prior)", sim.METHOD_RECORDED
    elif design != "constant":
        yield design, prowl, sim.METHOD_RECORDED


def simulation_tables(group: list[sim.Config], records: list[sim.Result]) -> Tables:
    """Summarize one set of fits, shared across equivalent settings at rho=0."""
    if len(records) != sim.N_REPLICATIONS:
        raise ValueError("Incomplete simulation sample")
    for b, record in enumerate(records, 1):
        if (
            record["config_id"] != group[0]["config_id"]
            or record["replication"] != b
            or record["seed"] != sim.BASE_SEED + b
            or record["n_test"] != sim.N_TEST
        ):
            raise ValueError(f"Unexpected simulation record at replication {b}")
    metrics = [r["metrics"] for r in records]
    tables: Tables = defaultdict(list)
    for config in group:
        design = config["design"]
        base: Row = {**config, "replications": len(records)}
        if config["n_total"] == 1000 and design in ("main", "constant"):
            for method in (*LEARNERS, *SELECTIONS, "Always -1", "Always +1"):
                row: Row = {**base, "method": method}
                for key in (
                    "target_value",
                    "target_regret",
                    "lower_regret",
                    "misclassification_rate",
                    "treatment_rate",
                ):
                    row.update(_summary(key, (m[method][key] for m in metrics)))
                tables["tab_simulation_metrics.csv"].append(row)

        for comparison, prowl, other in _comparisons(design):
            row = {
                **base,
                "comparison": comparison,
                "prowl_method": prowl,
                "comparator": other,
            }
            # Subtract within each replication before computing the standard error.
            for key in ("target_value", "lower_value"):
                differences = (m[prowl][key] - m[other][key] for m in metrics)
                row.update(_summary(f"{key}_difference", differences))
            bounds = (m[prowl]["confidence_bound"] for m in metrics)
            row.update(_summary("confidence_bound", bounds))
            tables["tab_simulation_supp.csv"].append(row)

        if design == "main" and config["envelope"] == "treatment_specific":
            # Keep the original figure CSV's summation order and precision.
            for method in PLOT_METHODS:
                values = [m[method]["target_regret"] for m in metrics]
                avg, se = mean(values), stdev(values) / sqrt(len(values))
                tables["simulation_results.csv"].append(
                    {
                        "scenario": config["scenario"],
                        "envelope": config["envelope"],
                        "omega": config["omega"],
                        "N": config["n_total"],
                        "rho": config["rho"],
                        "method": method,
                        "replications": len(values),
                        "target_regret": avg,
                        "mcse": se,
                        "ci_low": avg - 1.96 * se,
                        "ci_high": avg + 1.96 * se,
                    }
                )
    return tables


def clinical_tables(result: trial.Result) -> Tables:
    sizes = result["split_sizes"]
    if sizes != {"construction": 2412, "certification": 1809, "evaluation": 1809}:
        raise ValueError(f"Unexpected ELAIA-1 split {sizes}")
    base: Row = {
        "seed": trial.PRIMARY_SEED,
        "rho": 1.0,
        "prior": "family",
        "n_eval": sizes["evaluation"],
    }
    tables: Tables = defaultdict(list)
    for method, outcome in result["paired_differences"].items():
        difference, se = outcome["estimate"], outcome["se"]
        tables["actual_results.csv"].append(
            {
                "method": method,
                "reference": "Never alert",
                **base,
                "difference": difference,
                "se": se,
                "ci_low": difference - 1.96 * se,
                "ci_high": difference + 1.96 * se,
            }
        )

    outcomes = (
        "lower_value",
        "recorded_value",
        "composite_free",
        "mortality_risk",
        "alert_rate",
    )
    for method, metrics in result["method_metrics"].items():
        for name, fields in (
            ("tab_actual_values.csv", outcomes),
            ("tab_actual_supp.csv", tuple(trial.EVENT_FIELDS)),
        ):
            if name == "tab_actual_supp.csv" and method in LEARNERS:
                continue
            row: Row = {"method": method, **base}
            for key in fields:
                for stat in ("estimate", "se"):
                    row[f"{key}_{stat}"] = metrics[key][stat]
            tables[name].append(row)

    for method, key in (
        ("PROWL, deterministic", "det_reported_bound"),
        ("PROWL, randomized", "random_reported_bound"),
    ):
        tables["section_5_4_bounds.csv"].append(
            {
                "method": method,
                "reported_lower_bound": result["certificate"][key],
                "seed": trial.PRIMARY_SEED,
                "n_certification": sizes["certification"],
                "rho": 1,
                "prior": "family",
            }
        )
    return tables
