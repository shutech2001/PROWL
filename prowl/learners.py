from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import combinations
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from sklearn.svm import SVC

from .trees import DEPTHS, LEAF_SIZES, TreeGrid

type FloatArray = NDArray[np.float64]
type Actions = NDArray[np.int8]
type Features = tuple[FloatArray, FloatArray, FloatArray]
type Seed = int | np.random.SeedSequence
type FeatureFactory = Callable[[FloatArray], FeatureMap]


class FeatureMap(Protocol):
    tree_categorical: tuple[int, ...]

    def transform(self, x: FloatArray) -> Features: ...


PENALTIES = (0.001, 0.01, 0.1, 1.0)
LEARNERS = ("OWL", "RWL", "Q-learning", "Augmented hinge", "Policy tree")
COMPARATORS = ("OWL", "RWL", "Q-learning", "Policy tree")
REWARDS = ("R", "lower")


def _family(learner: str, reward: str) -> str:
    return f"{learner}({reward})"


def _candidates() -> tuple[tuple[str, ...], dict[str, tuple[int, ...]]]:
    # Both constant rules precede all learners in the tie-breaking order.
    families = ["Constant", "Constant"]
    groups: dict[str, tuple[int, ...]] = {}
    for reward in REWARDS:
        for learner in LEARNERS:
            family = _family(learner, reward)
            size = (
                len(DEPTHS) * len(LEAF_SIZES)
                if learner == "Policy tree"
                else 2 * len(PENALTIES)
            )
            groups[family] = tuple(range(len(families), len(families) + size))
            families.extend([family] * size)
    return tuple(families), groups


CANDIDATE_FAMILIES, FAMILY_INDICES = _candidates()


def _moments(x: FloatArray) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
    center = x.mean(axis=0)
    keep = np.ptp(x, axis=0) > 0.0
    scale = np.where(keep, x.std(axis=0), 1.0)
    return center, scale, keep


def _expanded(z: FloatArray) -> FloatArray:
    pairs = [z[:, i] * z[:, j] for i, j in combinations(range(min(5, z.shape[1])), 2)]
    return np.column_stack([z * z, *pairs])


class SimulationFeatures:
    tree_categorical: tuple[int, ...] = ()

    def __init__(self, train_x: FloatArray) -> None:
        self.center, self.scale, self.keep = _moments(train_x)
        self.extra_center, self.extra_scale, self.extra_keep = _moments(
            _expanded((train_x - self.center) / self.scale)
        )

    def transform(self, x: FloatArray) -> Features:
        z = (x - self.center) / self.scale
        linear = np.column_stack((np.ones(len(x)), z[:, self.keep]))
        extra = ((_expanded(z) - self.extra_center) / self.extra_scale)[
            :, self.extra_keep
        ]
        return linear, np.column_stack((linear, extra)), x


def ridge(
    features: FloatArray,
    targets: FloatArray,
    penalty: float,
    free: tuple[int, ...] = (0,),
) -> FloatArray:
    """Minimize mean squared error plus penalty/2 times the squared penalized norm."""
    p = features.shape[1]
    if not len(features):
        return np.zeros((p, *targets.shape[1:]))
    diagonal = np.full(p, 0.5 * penalty * len(features))
    diagonal[list(free)] = 0.0
    gram = features.T @ features
    gram.flat[:: p + 1] += diagonal
    rhs = features.T @ targets
    try:
        coefficients = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    return np.asarray(coefficients, dtype=np.float64)


def _sign(x: FloatArray) -> Actions:
    return np.where(x >= 0.0, 1, -1).astype(np.int8)


def _hinge(
    f: FloatArray,
    kernel: FloatArray,
    labels: NDArray[np.intp] | Actions,
    weights: FloatArray,
    penalty: float,
) -> FloatArray:
    """Linear SVM primal with an unpenalized intercept and sample-specific costs."""
    nonzero = weights > 0.0
    classes = np.unique(labels[nonzero])
    if len(classes) < 2 or f.shape[1] == 1:
        coef = np.zeros(f.shape[1])
        coef[0] = 1.0 if weights @ labels >= 0.0 else -1.0
        return coef
    model = SVC(C=1.0 / (len(f) * penalty), kernel="precomputed", tol=1e-4)
    if not nonzero.all():
        kernel = kernel[np.ix_(nonzero, nonzero)]
        f, labels, weights = f[nonzero], labels[nonzero], weights[nonzero]
    model.fit(kernel, labels, sample_weight=weights)
    slopes = model.dual_coef_[0] @ f[model.support_, 1:]
    return np.concatenate((model.intercept_, slopes))


def _rwl(
    v: FloatArray,
    residual: FloatArray,
    pi: FloatArray,
    owl: FloatArray,
    q: FloatArray,
    penalty: float,
) -> FloatArray:
    # The signed ramp decomposes into two translated convex Huber hinges.
    weights = np.abs(residual) / (len(v) * pi)
    positive = (residual > 0.0).astype(float)

    def objective(b: FloatArray, linear: FloatArray) -> tuple[float, FloatArray]:
        gap = positive - v @ b
        active = np.clip(gap, 0.0, 1.0)
        grad = v.T @ (-2.0 * weights * active) + linear
        grad[1:] += penalty * b[1:]
        value = (
            (weights * active) @ (2.0 * gap - active)
            + linear @ b
            + penalty / 2 * (b[1:] @ b[1:])
        )
        return value, grad

    best_loss = np.inf
    best = None
    for initial in (owl, q, -owl, -q):
        beta = initial
        for _ in range(200):
            linear = v.T @ (
                2.0 * weights * np.clip(1.0 - positive - v @ beta, 0.0, 1.0)
            )

            start = beta
            for ftol, maxiter, maxls in ((1e-12, 300, 20), (1e-13, 1200, 100)):
                result = minimize(
                    objective,
                    start,
                    args=(linear,),
                    jac=True,
                    method="L-BFGS-B",
                    options={
                        "gtol": 1e-7,
                        "ftol": ftol,
                        "maxiter": maxiter,
                        "maxls": maxls,
                    },
                )
                if (
                    result.success
                    or np.linalg.norm(np.asarray(result.jac), np.inf) <= 1e-5
                ):
                    break
                start = result.x
            else:
                raise ArithmeticError(
                    f"RWL convex optimization failed: {result.message}"
                )
            change = np.linalg.norm(result.x - beta)
            scale = max(1e-12, float(np.linalg.norm(beta)))
            beta = result.x
            if change <= 1e-6 * scale:
                break
        margin = v @ beta
        tail = np.maximum(1.0 - np.abs(margin), 0.0) ** 2
        ramp = np.where(margin >= 0.0, tail, 2.0 - tail)
        loss = float(
            np.mean(residual / pi * ramp) + penalty / 2 * (beta[1:] @ beta[1:])
        )
        if loss < best_loss:
            best_loss, best = loss, beta
    if best is None or not np.isfinite(best_loss):
        raise ArithmeticError("RWL returned a nonfinite objective")
    return best


def _arm_means(
    train: FloatArray,
    target: FloatArray,
    a: NDArray[np.intp],
    eval_features: FloatArray,
    penalty: float,
) -> FloatArray:
    predictions = [
        eval_features @ ridge(train[a == arm], target[a == arm], penalty)
        for arm in (-1, 1)
    ]
    return np.clip(np.stack(predictions, axis=1), 0.0, 1.0)


def _contrast(
    means: FloatArray, a: NDArray[np.intp], targets: FloatArray, pi: FloatArray
) -> FloatArray:
    arm_index = (a == 1).astype(int)
    observed: FloatArray = means[np.arange(len(a)), arm_index]
    correction = (targets - observed) * (a / pi)[:, None]
    return means[:, 1] - means[:, 0] + correction


def _folds(n: int, seed: Seed) -> Iterator[tuple[NDArray[np.bool_], NDArray[np.intp]]]:
    for held_out in np.array_split(np.random.default_rng(seed).permutation(n), 5):
        train = np.ones(n, dtype=bool)
        train[held_out] = False
        yield train, held_out


def _crossfit_tree_contrasts(
    x: FloatArray,
    a: NDArray[np.intp],
    targets: FloatArray,
    pi: FloatArray,
    factory: FeatureFactory,
    seed: Seed,
) -> FloatArray:
    contrasts = np.empty_like(targets)
    for train, held_out in _folds(len(x), seed):
        feature_map = factory(x[train])
        f = feature_map.transform(x[train])[1]
        fv = feature_map.transform(x[held_out])[1]
        means = _arm_means(f, targets[train], a[train], fv, 0.01)
        contrasts[held_out] = _contrast(
            means, a[held_out], targets[held_out], pi[held_out]
        )
    return contrasts


def _regression_grid(
    train_features: Features,
    lower: FloatArray,
    a: NDArray[np.intp],
    eval_features: Features,
) -> FloatArray:
    n = len(eval_features[0])
    n_models = 2 * len(PENALTIES)
    regressions = np.zeros((n, 1 + 2 * n_models, 2))
    for mi in (0, 1):
        f, fv = train_features[mi], eval_features[mi]
        for li, penalty in enumerate(PENALTIES):
            idx = mi * len(PENALTIES) + li
            pooled = np.clip(fv @ ridge(f, lower, penalty), 0.0, 1.0)
            regressions[:, 1 + idx, :] = pooled[:, None]
            regressions[:, 1 + n_models + idx, :] = _arm_means(f, lower, a, fv, penalty)
    return regressions


@dataclass
class LibraryResult:
    actions: Actions
    regressions: FloatArray
    cv_winners: dict[str, int]


def _fit_block(
    x: FloatArray,
    a: NDArray[np.intp],
    rewards: FloatArray,
    pi: FloatArray,
    eval_x: FloatArray,
    factory: FeatureFactory,
    seed: Seed,
    *,
    library: bool = False,
    winners: dict[str, int] | None = None,
) -> tuple[Actions, FloatArray | None]:
    feature_map = factory(x)
    ftrain = feature_map.transform(x)
    feval = feature_map.transform(eval_x)
    same = np.array_equal(rewards[:, 0], rewards[:, 1])
    unique_rewards = rewards[:, :1] if same else rewards
    cv_contrasts = _crossfit_tree_contrasts(x, a, unique_rewards, pi, factory, seed)
    tree_grid = TreeGrid(ftrain[2], feval[2], feature_map.tree_categorical)
    n_rules = len(CANDIDATE_FAMILIES)
    actions = np.zeros((len(eval_x), n_rules), dtype=np.int8)
    actions[:, 0] = -1
    actions[:, 1] = 1
    f2 = ftrain[1]
    residual = unique_rewards - np.clip(f2 @ ridge(f2, unique_rewards, 0.01), 0.0, 1.0)
    augmented_scores = None
    if library:
        means = _arm_means(f2, unique_rewards, a, f2, 0.01)
        augmented_scores = _contrast(means, a, unique_rewards, pi)
    # LIBSVM uses the same linear Gram matrix for all penalties and both outcomes.
    # Omitting the intercept here keeps its coefficient unpenalized.
    kernels = [f[:, 1:] @ f[:, 1:].T for f in ftrain[:2]]
    # Identical rewards also have identical CV scores and winning configurations.
    requested = set(winners.values()) if winners is not None else set(range(n_rules))
    for r, y in enumerate(unique_rewards.T):
        families = {name: _family(name, REWARDS[r]) for name in LEARNERS}
        tree_cols = FAMILY_INDICES[families["Policy tree"]]
        actions[:, tree_cols] = np.column_stack(tree_grid.predict(cv_contrasts[:, r]))
        for mi in (0, 1):
            f = ftrain[mi]
            fv = feval[mi]
            margin_features = np.ascontiguousarray(a[:, None] * f)
            q_features = np.column_stack((f, margin_features))
            for li, penalty in enumerate(PENALTIES):
                k = mi * len(PENALTIES) + li
                cols = {
                    name: FAMILY_INDICES[families[name]][k] for name in LEARNERS[:-1]
                }
                need_rwl = cols["RWL"] in requested
                if need_rwl or cols["OWL"] in requested:
                    owl = _hinge(f, kernels[mi], a, y / pi, penalty)
                    actions[:, cols["OWL"]] = _sign(fv @ owl)
                if need_rwl or cols["Q-learning"] in requested:
                    p = f.shape[1]
                    q = ridge(q_features, y, penalty, free=(0, p))[p:]
                    actions[:, cols["Q-learning"]] = _sign(fv @ q)
                if need_rwl:
                    beta = _rwl(margin_features, residual[:, r], pi, owl, q, penalty)
                    actions[:, cols["RWL"]] = _sign(fv @ beta)
                if augmented_scores is not None:
                    d = augmented_scores[:, r]
                    beta = _hinge(f, kernels[mi], _sign(d), np.abs(d), penalty)
                    actions[:, cols["Augmented hinge"]] = _sign(fv @ beta)
    if same:
        for name in LEARNERS:
            actions[:, FAMILY_INDICES[_family(name, "lower")]] = actions[
                :, FAMILY_INDICES[_family(name, "R")]
            ]
    regressions = _regression_grid(ftrain, rewards[:, 1], a, feval) if library else None
    return actions, regressions


def _cv_winners(
    x: FloatArray,
    a: NDArray[np.intp],
    rewards: FloatArray,
    pi: FloatArray,
    factory: FeatureFactory,
    seed: int,
) -> dict[str, int]:
    value_sums = np.zeros(len(CANDIDATE_FAMILIES))
    for fold, (train, held_out) in enumerate(_folds(len(x), seed)):
        actions, _ = _fit_block(
            x[train],
            a[train],
            rewards[train],
            pi[train],
            x[held_out],
            factory,
            np.random.SeedSequence([seed, fold + 1]),
        )
        for r, label in enumerate(REWARDS):
            weights = rewards[held_out, r] / pi[held_out]
            for learner in COMPARATORS:
                cols = FAMILY_INDICES[_family(learner, label)]
                value_sums[list(cols)] += weights @ (
                    actions[:, cols] == a[held_out, None]
                )
    winners = {}
    for label in REWARDS:
        for learner in COMPARATORS:
            family = _family(learner, label)
            cols = FAMILY_INDICES[family]
            winners[family] = cols[int(np.argmax(value_sums[list(cols)]))]
    return winners


def fit_library(
    x: FloatArray,
    a: NDArray[np.intp],
    recorded: FloatArray,
    lower: FloatArray,
    pi: FloatArray,
    eval_x: FloatArray,
    *,
    seed: int,
    feature_factory: FeatureFactory = SimulationFeatures,
    cv: bool = True,
) -> LibraryResult:
    """Fit the fixed 74 candidates and 17 outcome-regression pairs to construction rows.

    pi is the probability of the observed action. eval_x may stack certification
    and evaluation rows. Candidate action columns always use -1 and +1.
    """
    rewards = np.column_stack((recorded, lower))
    winners = _cv_winners(x, a, rewards, pi, feature_factory, seed) if cv else {}
    actions, means = _fit_block(
        x, a, rewards, pi, eval_x, feature_factory, seed, library=True
    )
    assert means is not None
    return LibraryResult(actions, means, winners)


def fit_full_comparators(
    x: FloatArray,
    a: NDArray[np.intp],
    recorded: FloatArray,
    lower: FloatArray,
    pi: FloatArray,
    eval_x: FloatArray,
    *,
    seed: int,
) -> dict[str, Actions]:
    """Tune and refit the eight learners on the full simulation sample."""
    rewards = np.column_stack((recorded, lower))
    winners = _cv_winners(x, a, rewards, pi, SimulationFeatures, seed)
    actions, _ = _fit_block(
        x, a, rewards, pi, eval_x, SimulationFeatures, seed, winners=winners
    )
    return {name: actions[:, index] for name, index in winners.items()}
