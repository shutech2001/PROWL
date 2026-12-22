from collections import Counter
from collections.abc import Sequence
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp

type FloatArray = NDArray[np.float64]


class Certificate(TypedDict):
    det_index: int
    det_bound: float
    random_weights: FloatArray
    random_bound: float
    lower_index: int
    recorded_index: int


def _empirical_values(
    actions: FloatArray,
    minus: FloatArray,
    plus: FloatArray,
    a: NDArray[np.intp],
    reward: FloatArray,
    propensity: FloatArray,
) -> FloatArray:
    minus_score = minus + ((a == -1) / propensity)[:, None] * (reward[:, None] - minus)
    plus_score = plus + ((a == 1) / propensity)[:, None] * (reward[:, None] - plus)
    baseline: FloatArray = minus_score.mean(axis=0)
    gain: FloatArray = actions.T @ (plus_score - minus_score)
    return baseline + gain / len(a)


def certify(
    actions: NDArray[np.int8],
    nuisance_minus: FloatArray,
    nuisance_plus: FloatArray,
    a: NDArray[np.intp],
    recorded: FloatArray,
    lower: FloatArray,
    observed_propensity: FloatArray | float,
    families: Sequence[str],
    epsilon: float = 0.5,
    uniform_prior: bool = False,
    delta: float = 0.05,
) -> Certificate:
    """Rule predictions are n by M, and arm-specific nuisance arrays are n by L."""
    n = len(a)
    minus, plus = nuisance_minus, nuisance_plus
    propensity = np.broadcast_to(np.asarray(observed_propensity, dtype=float), (n,))
    if (
        n < 2
        or minus.ndim != 2
        or minus.shape != plus.shape
        or minus.shape[0] != n
        or actions.shape != (n, len(families))
        or a.shape != (n,)
        or recorded.shape != (n,)
        or lower.shape != (n,)
        or not 0 < epsilon <= 0.5
        or not 0 < delta < 1
        or np.any(propensity < epsilon - 1e-12)
        or np.any(propensity > 1 - epsilon + 1e-12)
        or not np.all(np.isin(a, [-1, 1]))
        or not np.all(np.isin(actions, [-1, 0, 1]))
    ):
        raise ValueError("Invalid certification inputs")
    flags = np.ascontiguousarray(actions > 0, dtype=float)
    values = _empirical_values(flags, minus, plus, a, lower, propensity)
    recorded_values = _empirical_values(flags, minus, plus, a, recorded, propensity)
    if not (np.isfinite(values).all() and np.isfinite(recorded_values).all()):
        raise ValueError("Nonfinite empirical value")

    n_rules, n_regressions = values.shape
    family_sizes = Counter(families)
    p = (
        np.full(n_rules, 1 / n_rules)
        if uniform_prior
        else np.array([1 / (len(family_sizes) * family_sizes[f]) for f in families])
    )
    log_p = np.log(p)
    log_r = -np.log(n_regressions)
    k = 2 / epsilon - 1
    log_penalty = np.log((np.exp(1 / (12 * n)) * np.sqrt(np.pi * n / 2) + 2) / delta)
    eta_min = np.sqrt(8 * log_penalty / n)
    eta_max = np.sqrt(8 * (log_penalty - log_p.min() - log_r) / n)
    exp_max = int(np.ceil(np.log2(eta_max / eta_min)))
    grid = np.unique(
        np.r_[eta_min * 2.0 ** np.arange(exp_max + 1), 2.0 ** np.arange(-3, 4)]
    )

    # One column for each deterministic rule, then the randomized rule.
    bounds = np.empty((len(grid), n_rules + 1))
    rule_log_masses = np.empty((len(grid), n_rules))
    for i, eta in enumerate(grid):
        scaled = eta * (n / k) * values
        by_rule = log_p + logsumexp(scaled + log_r, axis=1)
        joint = logsumexp(by_rule)
        # Substitution of each exact Gibbs posterior cancels its KL and score terms.
        log_mass = np.append(by_rule, joint)
        exponent = (log_mass - log_penalty) / n - eta / (epsilon * k)
        bounds[i] = 1 / epsilon - k * np.expm1(exponent) / np.expm1(-eta)
        rule_log_masses[i] = by_rule - joint

    # Prefer earlier library rule in a tie, then the smaller learning rate.
    atom_bounds = bounds[:, :-1].T
    det, atom_temp = np.unravel_index(np.argmax(atom_bounds), atom_bounds.shape)
    mix_temp = int(np.argmax(bounds[:, -1]))
    weights = np.exp(rule_log_masses[mix_temp])
    return Certificate(
        det_index=int(det),
        det_bound=float(atom_bounds[det, atom_temp]),
        random_weights=weights / weights.sum(),
        random_bound=float(bounds[mix_temp, -1]),
        lower_index=int(np.argmax(values) // n_regressions),
        recorded_index=int(np.argmax(recorded_values) // n_regressions),
    )
