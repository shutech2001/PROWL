from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from prowl.certification import certify
from prowl.learners import (
    CANDIDATE_FAMILIES,
    PENALTIES,
    Features,
    FloatArray,
    fit_library,
    ridge,
)

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "real_world"
    / "AKI-alert-trial"
    / "ELAIA-1_deidentified_data_10-6-2020.csv"
)
CONTINUOUS = (
    "age",
    "baseline_creat",
    "creat_at_rand",
    "bun_at_rand",
    "pulse_at_rand",
    "resp_at_rand",
    "systolic_at_rand",
    "diastolic_at_rand",
    "sofa",
)
BINARY = ("sex", "icu", "chf", "diabetes", "hypertension", "malignancy")
COVARIATES = (*CONTINUOUS, *BINARY, "hospital")
EVENT_FIELDS = {
    "mortality_risk": "death14",
    "dialysis_risk": "dialysis14",
    "progression_risk": "aki_progression14",
    "composite_risk": "composite_outcome",
}
PRIMARY_SEED = 20261203

type Indices = NDArray[np.intp]
type Estimates = dict[str, dict[str, float]]


class Result(TypedDict):
    method_metrics: dict[str, Estimates]
    paired_differences: Estimates
    certificate: dict[str, float]
    split_sizes: dict[str, int]


def read_trial() -> pd.DataFrame:
    columns = ["id", "alert", *COVARIATES, *EVENT_FIELDS.values()]
    frame = pd.read_csv(DATA_PATH, usecols=columns)
    if len(frame) != 6030 or frame["id"].isna().any() or not frame["id"].is_unique:
        raise ValueError("Expected 6030 randomized records with distinct patient IDs.")
    for field in ["alert", *BINARY, *EVENT_FIELDS.values()]:
        if not frame[field].dropna().isin([0, 1]).all():
            raise ValueError(f"Unexpected binary field encoding for {field}")
    if frame["alert"].isna().any():
        raise ValueError("Missing randomized treatment")
    return frame


def split_indices(seed: int, n: int) -> tuple[Indices, Indices, Indices]:
    shuffled = np.random.default_rng(seed).permutation(n)
    construction, certification, evaluation = np.split(
        shuffled, [int(0.4 * n), int(0.7 * n)]
    )
    return construction, certification, evaluation


def utility(frame: pd.DataFrame) -> tuple[FloatArray, FloatArray]:
    """Minimize a binary outcome vector's total weight over the box and simplex."""
    w = np.array([0.60, 0.25, 0.15])
    width = np.array([0.10, 0.05, 0.05])
    event = frame[["death14", "dialysis14", "aki_progression14"]].to_numpy(float)
    favorable = np.where(np.isnan(event), 0, 1 - event)
    recorded = favorable @ w
    # Favorable mass must meet both the lower limits and the mass left
    # when all unfavorable weights reach their upper limits.
    low = np.maximum(favorable @ (w - width), 1 - (1 - favorable) @ (w + width))
    return recorded, np.clip(low, 0, recorded)


def _modes(x: FloatArray) -> FloatArray:
    modes = []
    for column in x.T:
        levels, counts = np.unique(column[~np.isnan(column)], return_counts=True)
        modes.append(levels[np.argmax(counts)] if counts.size else 0.0)
    return np.asarray(modes)


class ClinicalFeatures:
    """Two fold-specific regression maps and imputed covariates for tree splits."""

    def __init__(self, x: FloatArray) -> None:
        n_cont = len(CONTINUOUS)
        continuous = x[:, :n_cont]
        self.medians = np.asarray(
            [
                np.median(col[~np.isnan(col)]) if np.isfinite(col).any() else 0.0
                for col in continuous.T
            ]
        )
        continuous = np.where(np.isnan(continuous), self.medians, continuous)
        self.centers = continuous.mean(0)
        self.scales = continuous.std(0)
        self.scales[self.scales == 0] = 1.0
        self.modes = _modes(x[:, n_cont:])
        self.sites = np.unique(np.where(np.isnan(x[:, -1]), self.modes[-1], x[:, -1]))
        linear, extra = self._columns(x)
        self.keep_linear = np.ptp(linear, axis=0) > 0
        self.keep_extra = np.ptp(extra, axis=0) > 0
        extra = extra[:, self.keep_extra]
        self.extra_center = extra.mean(axis=0)
        self.extra_scale = np.maximum(extra.std(axis=0), np.finfo(float).tiny)
        # Hospital indicators, missingness indicators and binary variables
        # use categorical splits after the constant columns are removed.
        categorical = np.flatnonzero(self.keep_linear) >= n_cont
        self.tree_categorical = tuple(map(int, np.flatnonzero(categorical)))

    def _columns(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        n_cont = len(CONTINUOUS)
        c = x[:, :n_cont]
        miss = np.isnan(c)
        z = (np.where(miss, self.medians, c) - self.centers) / self.scales
        cats = x[:, n_cont:]
        cats = np.where(np.isnan(cats), self.modes, cats)
        known = cats[:, -1:] == self.sites
        # Give unseen sites their own indicator before dropping constant columns.
        site_columns = np.column_stack((known, ~known.any(axis=1)))
        linear = np.column_stack((z, miss, cats[:, : len(BINARY)], site_columns))
        interactions = [
            site_columns * z[:, [CONTINUOUS.index(field)]]
            for field in ("age", "baseline_creat", "sofa")
        ]
        return linear, np.column_stack((z * z, *interactions))

    def transform(self, x: FloatArray) -> Features:
        linear, extra = self._columns(x)
        tree = linear[:, self.keep_linear]
        linear = np.column_stack((np.ones(len(x)), tree))
        expanded = (extra[:, self.keep_extra] - self.extra_center) / self.extra_scale
        return linear, np.column_stack((linear, expanded)), tree


def _evaluation_scores(
    x: FloatArray,
    a: Indices,
    targets: dict[str, FloatArray],
    train: Indices,
    evaluation: Indices,
) -> dict[str, FloatArray]:
    """Tune a ridge regression per outcome and arm, then compute evaluation scores."""
    y = np.column_stack(list(targets.values()))
    predictions = np.empty((len(evaluation), 2, len(targets)))
    for ai, arm in enumerate((-1, 1)):
        arm_rows = train[a[train] == arm]
        rng = np.random.default_rng(np.random.SeedSequence([PRIMARY_SEED, 71, ai]))
        folds = np.array_split(rng.permutation(arm_rows), 5)
        error = np.zeros((2, len(PENALTIES), len(targets)))
        for held in folds:
            rows = np.concatenate([fold for fold in folds if fold is not held])
            feature_map = ClinicalFeatures(x[rows])
            train_maps = feature_map.transform(x[rows])[:2]
            held_maps = feature_map.transform(x[held])[:2]
            for m, (phi, phi_held) in enumerate(
                zip(train_maps, held_maps, strict=True)
            ):
                for j, penalty in enumerate(PENALTIES):
                    pred = np.clip(phi_held @ ridge(phi, y[rows], penalty), 0, 1)
                    error[m, j] += ((pred - y[held]) ** 2).sum(axis=0)
        winners = error.reshape(2 * len(PENALTIES), -1).argmin(axis=0)
        feature_map = ClinicalFeatures(x[arm_rows])
        train_maps = feature_map.transform(x[arm_rows])[:2]
        test_maps = feature_map.transform(x[evaluation])[:2]
        for k in np.unique(winners):
            m, j = divmod(int(k), len(PENALTIES))
            target_ids = np.flatnonzero(winners == k)
            coefficients = ridge(
                train_maps[m], y[arm_rows][:, target_ids], PENALTIES[j]
            )
            predictions[:, ai, target_ids] = np.clip(
                test_maps[m] @ coefficients, 0.0, 1.0
            )

        # Equal randomization gives each matching arm an inverse weight of two.
        match = a[evaluation] == arm
        predictions[match, ai, :] += 2 * (
            y[evaluation[match]] - predictions[match, ai, :]
        )

    scores = {name: predictions[:, :, i] for i, name in enumerate(targets)}
    scores["composite_free"] = 1 - scores["composite_risk"]
    return scores


def _estimate(v: FloatArray) -> dict[str, float]:
    return {
        "estimate": float(np.mean(v)),
        "se": float(np.std(v, ddof=1) / np.sqrt(len(v))),
    }


def _summarize(
    policies: dict[str, FloatArray], scores: dict[str, FloatArray]
) -> tuple[dict[str, Estimates], Estimates]:
    metrics = {}
    pairs = {}
    never_alert = scores["lower_value"][:, 0]
    for method, prob in policies.items():
        vals = {
            name: arms[:, 0] + prob * (arms[:, 1] - arms[:, 0])
            for name, arms in scores.items()
        }
        vals["alert_rate"] = prob
        metrics[method] = {name: _estimate(v) for name, v in vals.items()}
        if method != "Never alert":
            pairs[method] = _estimate(vals["lower_value"] - never_alert)
    return metrics, pairs


def run_job() -> Result:
    frame = read_trial()
    x = frame[list(COVARIATES)].to_numpy(float)
    a = 2 * frame["alert"].to_numpy(dtype=int) - 1
    pi = np.full(len(a), 0.5)
    construction, certification, evaluation = split_indices(PRIMARY_SEED, len(a))
    train = np.r_[construction, certification]
    query = np.r_[certification, evaluation]
    recorded, lower = utility(frame)
    lib = fit_library(
        x[construction],
        a[construction],
        recorded[construction],
        lower[construction],
        pi[construction],
        x[query],
        seed=PRIMARY_SEED,
        feature_factory=ClinicalFeatures,
    )
    nc = len(certification)
    selection = certify(
        lib.actions[:nc],
        lib.regressions[:nc, :, 0],
        lib.regressions[:nc, :, 1],
        a[certification],
        recorded[certification],
        lower[certification],
        pi[certification],
        CANDIDATE_FAMILIES,
    )
    indices = {
        "Never alert": 0,
        "Always alert": 1,
        **lib.cv_winners,
        "Lower-value selection": selection["lower_index"],
        "Recorded-value selection": selection["recorded_index"],
        "PROWL, deterministic": selection["det_index"],
    }
    alert = lib.actions[nc:] == 1
    policies = {name: alert[:, i].astype(float) for name, i in indices.items()}
    policies["PROWL, randomized"] = alert @ selection["random_weights"]

    targets = {"recorded_value": recorded, "lower_value": lower}
    for name, field in EVENT_FIELDS.items():
        raw = frame[field].to_numpy(float)
        if np.isnan(raw[evaluation]).any():
            raise ValueError(f"Missing evaluation outcome in {field}")
        targets[name] = np.where(np.isnan(raw), 0.0, raw)
    scores = _evaluation_scores(x, a, targets, train, evaluation)
    metrics, pairs = _summarize(policies, scores)
    return {
        "method_metrics": metrics,
        "paired_differences": pairs,
        "certificate": {
            "det_reported_bound": max(0.0, selection["det_bound"]),
            "random_reported_bound": max(0.0, selection["random_bound"]),
        },
        "split_sizes": {
            "construction": len(construction),
            "certification": len(certification),
            "evaluation": len(evaluation),
        },
    }
