from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

DEPTHS = (1, 2)
LEAF_SIZES = (20, 40)


@dataclass(frozen=True)
class Split:
    column: int
    value: float
    categorical: bool

    def left(self, x: NDArray[np.float64]) -> NDArray[np.bool_]:
        values = x[:, self.column]
        if self.categorical:
            return np.equal(values, self.value)
        return np.less_equal(values, self.value)


class TreeGrid:
    """Cache node sizes and evaluate all root/child combinations by matrix products."""

    def __init__(
        self,
        x: NDArray[np.float64],
        eval_x: NDArray[np.float64],
        categorical: tuple[int, ...],
    ) -> None:
        self.eval_x = eval_x
        self.splits: list[Split] = []
        deciles = np.arange(1, 10) / 10
        for column, values in enumerate(x.T):
            is_category = column in categorical
            thresholds = np.unique(
                values if is_category else np.quantile(values, deciles)
            )
            for value in thresholds:
                split = Split(column, value, is_category)
                mask = split.left(x)
                if mask.any() and not mask.all():
                    self.splits.append(split)
        self.n = len(x)
        if self.splits:
            self.mask = np.column_stack([s.left(x) for s in self.splits]).astype(float)
            self.left = self.mask.sum(axis=0)
            self.both_left = self.mask.T @ self.mask

    def predict(self, contrast: NDArray[np.float64]) -> list[NDArray[np.int8]]:
        """Return validation actions for depth/leaf grids (1/20, 1/40, 2/20, 2/40)."""
        total = contrast.sum()
        root_leaf = np.full(len(self.eval_x), 1 if total >= 0 else -1, dtype=np.int8)
        if not self.splits:
            return [root_leaf] * (len(DEPTHS) * len(LEAF_SIZES))

        left_value = self.mask.T @ contrast
        ll_value = self.mask.T @ (self.mask * contrast[:, None])
        # Rows index the root split, columns the prospective child split.
        other_value = total - left_value
        lr_value = left_value[:, None] - ll_value
        rl_value = left_value[None, :] - ll_value
        rr_value = other_value[:, None] - rl_value
        ll_size = self.both_left
        lr_size = self.left[:, None] - ll_size
        rl_size = self.left[None, :] - ll_size
        rr_size = self.n - self.left[:, None] - rl_size
        indices = np.arange(len(self.splits))
        best_actions = {}
        single_left = np.maximum(left_value, 0.0)
        single_right = np.maximum(other_value, 0.0)
        for leaf_size in LEAF_SIZES:
            valid_root = (self.left >= leaf_size) & (self.n - self.left >= leaf_size)
            scores_left = np.where(
                (ll_size >= leaf_size) & (lr_size >= leaf_size),
                np.maximum(ll_value, 0.0) + np.maximum(lr_value, 0.0),
                -np.inf,
            )
            scores_right = np.where(
                (rl_size >= leaf_size) & (rr_size >= leaf_size),
                np.maximum(rl_value, 0.0) + np.maximum(rr_value, 0.0),
                -np.inf,
            )
            child_left = scores_left.argmax(axis=1)
            child_right = scores_right.argmax(axis=1)
            split_left = scores_left[indices, child_left] > single_left
            split_right = scores_right[indices, child_right] > single_right
            for depth in DEPTHS:
                left_gain = (
                    single_left
                    if depth == 1
                    else np.maximum(single_left, scores_left[indices, child_left])
                )
                right_gain = (
                    single_right
                    if depth == 1
                    else np.maximum(single_right, scores_right[indices, child_right])
                )
                objective = np.where(valid_root, left_gain + right_gain, -np.inf)
                root = int(objective.argmax())
                if objective[root] <= max(total, 0.0):
                    best_actions[depth, leaf_size] = root_leaf
                    continue
                root_mask = self.splits[root].left(self.eval_x)
                left_action = left_value[root] >= 0.0
                right_action = other_value[root] >= 0.0
                if depth == 2 and split_left[root]:
                    k = child_left[root]
                    mask = self.splits[k].left(self.eval_x)
                    left_action = np.where(
                        mask, ll_value[root, k] >= 0.0, lr_value[root, k] >= 0.0
                    )
                if depth == 2 and split_right[root]:
                    k = child_right[root]
                    mask = self.splits[k].left(self.eval_x)
                    right_action = np.where(
                        mask, rl_value[root, k] >= 0.0, rr_value[root, k] >= 0.0
                    )
                chosen_positive = np.where(root_mask, left_action, right_action)
                best_actions[depth, leaf_size] = np.where(
                    chosen_positive, 1, -1
                ).astype(np.int8)
        return [best_actions[d, m] for d in DEPTHS for m in LEAF_SIZES]
