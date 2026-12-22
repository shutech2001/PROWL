from itertools import product
from typing import NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from prowl.certification import certify
from prowl.learners import (
    CANDIDATE_FAMILIES,
    FloatArray,
    fit_full_comparators,
    fit_library,
)

BASE_SEED = 20261203
N_REPLICATIONS = 500
N_TEST = 10_000
SAMPLE_SIZE_AND_RHO = (
    (1000, 0.0),
    (1000, 0.5),
    (1000, 1.0),
    (1000, 2.0),
    (400, 1.0),
    (2000, 1.0),
    (5000, 1.0),
)
METHOD_DETERMINISTIC = "PROWL deterministic"
METHOD_RANDOMIZED = "PROWL randomized"
METHOD_LOWER = "Lower-value selection"
METHOD_RECORDED = "Recorded-value selection"


class Config(TypedDict):
    config_id: str
    design: str
    scenario: str
    envelope: str
    n_total: int
    rho: float
    omega: float
    n_covariates: int
    assignment: str


class Result(TypedDict):
    config_id: str
    replication: int
    seed: int
    n_test: int
    metrics: dict[str, dict[str, float]]


def enumerate_jobs() -> list[Config]:
    configs: list[Config] = []
    for design in (
        "main",
        "twenty_covariates",
        "unequal_assignment",
        "omega_zero",
        "constant",
    ):
        scenarios = ("constant",) if design == "constant" else ("linear", "circular")
        omegas = (0.0,) if design == "omega_zero" else (0.5, 1.0)
        for (n, rho), scenario, envelope, omega in product(
            SAMPLE_SIZE_AND_RHO, scenarios, ("common", "treatment_specific"), omegas
        ):
            if design == "constant" and n != 1000:
                continue
            configs.append(
                {
                    "config_id": (
                        f"{design}__{scenario}__{envelope}__N{n}"
                        f"__rho{rho:g}__omega{omega:g}"
                    ),
                    "design": design,
                    "scenario": scenario,
                    "envelope": envelope,
                    "n_total": n,
                    "rho": rho,
                    "omega": omega,
                    "n_covariates": 20 if design == "twenty_covariates" else 5,
                    "assignment": "unequal"
                    if design == "unequal_assignment"
                    else "equal",
                }
            )
    return configs


def _means(config: Config, x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the target means and U for arms -1,+1, respectively."""
    h = (x[:, 0] + x[:, 1] + 2 * x[:, 2] + 0.5 * x[:, 3]) / 4.5
    if config["scenario"] == "linear":
        tau = (0.3 - x[:, 0] - x[:, 1]) / 2.3
    elif config["scenario"] == "circular":
        tau = (0.8 - x[:, 0] ** 2 - x[:, 1] ** 2) / 1.2
    elif config["scenario"] == "constant":
        tau = np.full(len(x), -1.0)
    else:
        raise ValueError(f"Unknown scenario: {config['scenario']}")
    target = np.column_stack((0.5 + 0.05 * h - 0.10 * tau, 0.5 + 0.05 * h + 0.10 * tau))
    rho = config["rho"]
    if config["envelope"] == "common":
        u = np.full_like(target, 0.06 * rho)
    elif config["envelope"] == "treatment_specific":
        u = np.column_stack(
            (np.full(len(x), 0.02 * rho), rho * (0.02 + 0.10 * (x[:, 0] > 0)))
        )
    else:
        raise ValueError(f"Unknown envelope: {config['envelope']}")
    return target, u


def _covariates(config: Config, n: int, stream: np.random.SeedSequence) -> FloatArray:
    # Column-wise draws preserve the first five covariates when adding noise.
    return (
        np.random.default_rng(stream)
        .uniform(-1, 1, (config["n_covariates"], n))
        .T.copy()
    )


class Observations(NamedTuple):
    x: FloatArray
    a: NDArray[np.intp]
    recorded: FloatArray
    lower: FloatArray
    propensity: FloatArray


def _observations(
    config: Config, n: int, stream: np.random.SeedSequence
) -> Observations:
    x_stream, a_stream, noise_minus_stream, noise_plus_stream = stream.spawn(4)
    x = _covariates(config, n, x_stream)
    p_plus = (
        0.2 + 0.6 * expit(x[:, 0] - x[:, 1])
        if config["assignment"] == "unequal"
        else np.full(n, 0.5)
    )
    arm_plus = np.random.default_rng(a_stream).uniform(size=n) < p_plus
    target_means, u = _means(config, x)
    noise_minus = np.random.default_rng(noise_minus_stream).uniform(-1, 1, n)
    noise_plus = np.random.default_rng(noise_plus_stream).uniform(-1, 1, n)
    arms = arm_plus.astype(int)
    observed_u = u[np.arange(n), arms]
    target = target_means[np.arange(n), arms] + 0.05 * np.where(
        arm_plus, noise_plus, noise_minus
    )
    recorded = target + config["omega"] * observed_u
    lower = recorded - observed_u
    return Observations(
        x,
        np.where(arm_plus, 1, -1),
        recorded,
        lower,
        np.where(arm_plus, p_plus, 1 - p_plus),
    )


class TestValues:
    """Oracle metrics on the same independent covariates for every method."""

    def __init__(self, config: Config, x: FloatArray) -> None:
        self.target, u = _means(config, x)
        self.lower = self.target - (1 - config["omega"]) * u
        self.target_optimal_plus = self.target[:, 1] >= self.target[:, 0]
        self.lower_optimal_plus = self.lower[:, 1] >= self.lower[:, 0]

    def evaluate(self, probability: FloatArray | NDArray[np.bool_]) -> dict[str, float]:
        p_plus = np.asarray(probability, dtype=float)
        p_minus = 1 - p_plus
        target_error = np.where(self.target_optimal_plus, p_minus, p_plus)
        lower_error = np.where(self.lower_optimal_plus, p_minus, p_plus)

        def value(means: FloatArray) -> float:
            return float(np.mean(p_minus * means[:, 0] + p_plus * means[:, 1]))

        return {
            "target_value": value(self.target),
            "lower_value": value(self.lower),
            "target_regret": float(
                np.mean(target_error * np.abs(self.target[:, 1] - self.target[:, 0]))
            ),
            "lower_regret": float(
                np.mean(lower_error * np.abs(self.lower[:, 1] - self.lower[:, 0]))
            ),
            "misclassification_rate": float(target_error.mean()),
            "treatment_rate": float(p_plus.mean()),
        }


def run_job(config: Config, b: int) -> Result:
    """Fit and evaluate all methods reported for one simulation replicate."""
    if not 1 <= b <= N_REPLICATIONS:
        raise ValueError(f"Replication number must be between 1 and {N_REPLICATIONS}.")
    seed = BASE_SEED + b
    cstream, sstream, tstream, cvstream, full_cvstream = np.random.SeedSequence(
        seed
    ).spawn(5)
    n = config["n_total"] // 2
    construction = _observations(config, n, cstream)
    certification = _observations(config, n, sstream)
    test_x = _covariates(config, N_TEST, tstream)
    evaluator = TestValues(config, test_x)
    compare_learners = config["design"] in ("main", "constant")
    lib = fit_library(
        *construction,
        np.vstack((certification.x, test_x)),
        seed=int(cvstream.generate_state(1)[0]),
        cv=compare_learners,
    )
    test_plus = lib.actions[n:] == 1
    cached: dict[int, dict[str, float]] = {}

    def rule_metrics(index: int) -> dict[str, float]:
        if index not in cached:
            cached[index] = evaluator.evaluate(test_plus[:, index])
        return cached[index].copy()

    metrics: dict[str, dict[str, float]] = {}
    if compare_learners:
        metrics["Always -1"] = rule_metrics(0)
        metrics["Always +1"] = rule_metrics(1)
        for key, idx in lib.cv_winners.items():
            metrics[key] = rule_metrics(idx)

    epsilon = 0.2 if config["assignment"] == "unequal" else 0.5
    for uniform in (False, True) if config["design"] == "main" else (False,):
        decision = certify(
            lib.actions[:n],
            lib.regressions[:n, :, 0],
            lib.regressions[:n, :, 1],
            certification.a,
            certification.recorded,
            certification.lower,
            certification.propensity,
            CANDIDATE_FAMILIES,
            epsilon=epsilon,
            uniform_prior=uniform,
        )
        suffix = " (uniform prior)" if uniform else ""
        deterministic = rule_metrics(decision["det_index"])
        deterministic["confidence_bound"] = max(0.0, decision["det_bound"])
        metrics[METHOD_DETERMINISTIC + suffix] = deterministic
        if uniform:
            continue
        metrics[METHOD_RECORDED] = rule_metrics(decision["recorded_index"])
        if compare_learners:
            metrics[METHOD_LOWER] = rule_metrics(decision["lower_index"])
            # Guard against roundoff when the posterior probabilities sum to one.
            random_plus = np.clip(test_plus @ decision["random_weights"], 0, 1)
            randomized = evaluator.evaluate(random_plus)
            randomized["confidence_bound"] = max(0.0, decision["random_bound"])
            metrics[METHOD_RANDOMIZED] = randomized

    if config["design"] == "main":
        actions = fit_full_comparators(
            np.vstack((construction.x, certification.x)),
            np.concatenate((construction.a, certification.a)),
            np.concatenate((construction.recorded, certification.recorded)),
            np.concatenate((construction.lower, certification.lower)),
            np.concatenate((construction.propensity, certification.propensity)),
            test_x,
            seed=int(full_cvstream.generate_state(1)[0]),
        )
        for name, policy_actions in actions.items():
            metrics[f"Full-sample {name}"] = evaluator.evaluate(policy_actions == 1)

    return {
        "config_id": config["config_id"],
        "replication": b,
        "seed": seed,
        "n_test": N_TEST,
        "metrics": metrics,
    }
