"""Loss functions with per-axis and activity-weighted formulations for Behavioral Cloning (E05-I4..I6.1).

Formulation (Section 6 of E05-I6.1):
    L_weighted = sum_{i,j}(w_j * a_ij * SmoothL1(yhat_ij, y_ij; beta)) / sum_{i,j}(w_j * a_ij)

Where:
- `i`: sample index in batch, `j`: axis index in `[throttle, yaw, pitch, roll]`.
- `w_j > 0`: fixed axis weight for axis `j`.
- `a_ij > 0`: activity multiplier derived EXCLUSIVELY from human ground-truth target `y_ij`:
    - `active_weight` if `|y_ij - center_j| > active_threshold` (0.05)
    - `neutral_weight` otherwise
  with `center = [0.5, 0.0, 0.0, 0.0]`. Note: `0.5` for throttle is a statistical reference,
  not physical hover or zero power. Predictions `yhat_ij` are NEVER used to determine `a_ij`.
- When `w_j = 1.0`, `active_weight = 1.0`, and `neutral_weight = 1.0`, `L_weighted` reproduces
  exact unweighted `SmoothL1Loss(beta, reduction='mean')` within floating-point precision.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from neuropilot.bc.config import ACTIVE_THRESHOLD, AXIS_CENTERS, TARGET_ORDER


def _validate_positive_finite(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a positive finite float, got {val!r} ({type(val).__name__}).")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be strictly positive and finite, got {val!r}.")
    return f


def _validate_nonneg_finite(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite float, got {val!r} ({type(val).__name__}).")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {val!r}.")
    return f


class SmoothL1PerAxisLoss:
    """Elementwise SmoothL1Loss supporting optional axis and target-activity weighting.

    Always computes both the weighted optimization objective and the exact unweighted
    reference SmoothL1 loss (`weights = [1, 1, 1, 1]`, `active_weight = neutral_weight = 1.0`)
    plus detailed per-axis and active/neutral participation diagnostics.
    """

    def __init__(
        self,
        *,
        beta: float = 0.10,
        axis_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
        active_weight: float = 1.0,
        neutral_weight: float = 1.0,
        active_threshold: float = ACTIVE_THRESHOLD,
    ) -> None:
        self.beta = _validate_positive_finite("beta", beta)
        if len(axis_weights) != 4:
            raise ValueError(f"axis_weights must have exactly 4 values {TARGET_ORDER}, got {axis_weights!r}.")
        self.axis_weights: tuple[float, float, float, float] = tuple(
            _validate_positive_finite(f"axis_weights[{TARGET_ORDER[i]}]", w)
            for i, w in enumerate(axis_weights)
        )  # type: ignore[assignment]
        self.active_weight = _validate_positive_finite("active_weight", active_weight)
        self.neutral_weight = _validate_positive_finite("neutral_weight", neutral_weight)
        self.active_threshold = _validate_nonneg_finite("active_threshold", active_threshold)
        self.centers: tuple[float, float, float, float] = tuple(AXIS_CENTERS[ax] for ax in TARGET_ORDER)  # type: ignore[assignment]

    @property
    def is_weighted(self) -> bool:
        return (
            any(abs(w - 1.0) > 1e-12 for w in self.axis_weights)
            or abs(self.active_weight - 1.0) > 1e-12
            or abs(self.neutral_weight - 1.0) > 1e-12
        )

    def compute_weights(self, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute detached elementwise weights `W_ij = w_j * a_ij` strictly from human targets."""
        if targets.ndim != 2 or targets.shape[1] != 4:
            raise ValueError(f"Expected targets of shape (B, 4), got {tuple(targets.shape)}.")
        with torch.no_grad():
            t = targets.detach()
            centers = t.new_tensor(self.centers).view(1, 4)
            is_active = (t - centers).abs() > self.active_threshold  # (B, 4) bool
            act_mult = torch.where(
                is_active,
                t.new_full((1,), self.active_weight),
                t.new_full((1,), self.neutral_weight),
            )
            axis_w = t.new_tensor(self.axis_weights).view(1, 4)
            weights = axis_w * act_mult
            if not torch.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError("Computed loss weights contain non-finite or non-positive values.")
        return weights, is_active

    def compute_detailed(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        *,
        physical_targets: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Return differentiable weighted loss plus unweighted loss and contribution diagnostics."""
        if preds.shape != targets.shape or preds.ndim != 2 or preds.shape[1] != 4:
            raise ValueError(
                f"Expected preds and targets of shape (B, 4), got {tuple(preds.shape)} vs {tuple(targets.shape)}."
            )
        elem = F.smooth_l1_loss(preds, targets, beta=self.beta, reduction="none")  # (B, 4)
        weights, is_active = self.compute_weights(targets if physical_targets is None else physical_targets)
        weights = weights.to(dtype=elem.dtype)

        weight_sum = weights.sum()
        weighted_elem = weights * elem
        weighted_loss = weighted_elem.sum() / weight_sum

        unweighted_loss = elem.mean().detach()
        axis_means_unweighted = elem.detach().mean(dim=0)  # (4,)
        per_axis_unweighted = {ax: axis_means_unweighted[i] for i, ax in enumerate(TARGET_ORDER)}

        # Contribution diagnostics (detached, exact FP32/FP64 safe)
        with torch.no_grad():
            w_f = weights.detach().float()
            we_f = weighted_elem.detach().float()
            w_tot = float(w_f.sum().item())
            we_tot = float(we_f.sum().item())
            axis_w_sums = w_f.sum(dim=0)
            axis_we_sums = we_f.sum(dim=0)
            active_mask_f = is_active.float()
            neutral_mask_f = (~is_active).float()

            per_axis_weight_sum = {ax: float(axis_w_sums[i].item()) for i, ax in enumerate(TARGET_ORDER)}
            per_axis_weighted_err_sum = {ax: float(axis_we_sums[i].item()) for i, ax in enumerate(TARGET_ORDER)}
            per_axis_active_count = {ax: int(is_active[:, i].sum().item()) for i, ax in enumerate(TARGET_ORDER)}
            per_axis_neutral_count = {ax: int((~is_active[:, i]).sum().item()) for i, ax in enumerate(TARGET_ORDER)}

            active_w_sum = float((w_f * active_mask_f).sum().item())
            neutral_w_sum = float((w_f * neutral_mask_f).sum().item())
            active_we_sum = float((we_f * active_mask_f).sum().item())
            neutral_we_sum = float((we_f * neutral_mask_f).sum().item())

        return {
            "weighted_loss": weighted_loss,
            "unweighted_loss": unweighted_loss,
            "per_axis_unweighted": per_axis_unweighted,
            "weight_sum": w_tot,
            "weighted_err_sum": we_tot,
            "batch_mean_weight": w_tot / max(float(elem.numel()), 1.0),
            "per_axis_weight_sum": per_axis_weight_sum,
            "per_axis_weighted_err_sum": per_axis_weighted_err_sum,
            "per_axis_active_count": per_axis_active_count,
            "per_axis_neutral_count": per_axis_neutral_count,
            "active_weight_sum": active_w_sum,
            "neutral_weight_sum": neutral_w_sum,
            "active_weighted_err_sum": active_we_sum,
            "neutral_weighted_err_sum": neutral_we_sum,
        }

    def __call__(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Backward-compatible interface returning `(weighted_loss, per_axis_unweighted_losses)`."""
        det = self.compute_detailed(preds, targets)
        return det["weighted_loss"], det["per_axis_unweighted"]


ActivityAxisWeightedSmoothL1Loss = SmoothL1PerAxisLoss


def compute_dataset_weighting_diagnostics(
    y_targets: np.ndarray,
    *,
    axis_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    active_weight: float = 1.0,
    neutral_weight: float = 1.0,
    active_threshold: float = ACTIVE_THRESHOLD,
) -> dict[str, Any]:
    """Compute exact analytical weight participation on real training targets (Section 11).

    Clearly distinguishes nominal weights and effective weight participation in the objective
    (before seeing any model predictions) from realized error contributions during training.
    """
    yt = np.asarray(y_targets, dtype=np.float64)
    if yt.ndim != 2 or yt.shape[1] != 4:
        raise ValueError(f"Expected targets of shape (N, 4), got {yt.shape}.")
    n = int(yt.shape[0])
    if n == 0:
        raise ValueError("Cannot compute weighting diagnostics on empty target array.")

    aw = [_validate_positive_finite(f"axis_weights[{TARGET_ORDER[i]}]", w) for i, w in enumerate(axis_weights)]
    act_w = _validate_positive_finite("active_weight", active_weight)
    neu_w = _validate_positive_finite("neutral_weight", neutral_weight)
    thr = _validate_nonneg_finite("active_threshold", active_threshold)

    centers = np.asarray([AXIS_CENTERS[ax] for ax in TARGET_ORDER], dtype=np.float64)[None, :]
    is_active = np.abs(yt - centers) > thr  # (N, 4)
    act_mult = np.where(is_active, act_w, neu_w)
    axis_arr = np.asarray(aw, dtype=np.float64)[None, :]
    weights = axis_arr * act_mult  # (N, 4)

    total_w = float(np.sum(weights))
    total_active_w = float(np.sum(weights[is_active]))
    total_neutral_w = float(np.sum(weights[~is_active]))
    total_elements = int(weights.size)
    total_active_elems = int(np.sum(is_active))
    total_neutral_elems = total_elements - total_active_elems

    per_axis: dict[str, Any] = {}
    for j, ax in enumerate(TARGET_ORDER):
        col_act = is_active[:, j]
        col_w = weights[:, j]
        n_act = int(np.sum(col_act))
        n_neu = n - n_act
        w_sum_ax = float(np.sum(col_w))
        w_act_ax = float(np.sum(col_w[col_act])) if n_act > 0 else 0.0
        w_neu_ax = float(np.sum(col_w[~col_act])) if n_neu > 0 else 0.0
        per_axis[ax] = {
            "axis_weight_nominal": aw[j],
            "active_count": n_act,
            "neutral_count": n_neu,
            "active_frequency": round(n_act / n, 6),
            "neutral_frequency": round(n_neu / n, 6),
            "mean_weight": round(float(np.mean(col_w)), 6),
            "effective_weight_share_of_objective": round(w_sum_ax / total_w, 6),
            "active_weight_share_within_axis": round(w_act_ax / w_sum_ax, 6) if w_sum_ax > 0 else None,
            "neutral_weight_share_within_axis": round(w_neu_ax / w_sum_ax, 6) if w_sum_ax > 0 else None,
            "active_weight_share_of_total_objective": round(w_act_ax / total_w, 6),
            "neutral_weight_share_of_total_objective": round(w_neu_ax / total_w, 6),
        }

    return {
        "n_samples": n,
        "total_elements": total_elements,
        "nominal_config": {
            "axis_weights": {ax: aw[i] for i, ax in enumerate(TARGET_ORDER)},
            "active_weight": act_w,
            "neutral_weight": neu_w,
            "active_threshold": thr,
            "throttle_center_note": "0.5 is a statistical reference, not physical hover or zero power.",
        },
        "overall": {
            "mean_element_weight": round(total_w / total_elements, 6),
            "active_elements_count": total_active_elems,
            "neutral_elements_count": total_neutral_elems,
            "active_elements_fraction": round(total_active_elems / total_elements, 6),
            "effective_active_weight_share": round(total_active_w / total_w, 6),
            "effective_neutral_weight_share": round(total_neutral_w / total_w, 6),
            "effective_active_to_neutral_weight_ratio": (
                round(total_active_w / total_neutral_w, 6) if total_neutral_w > 0 else None
            ),
        },
        "per_axis": per_axis,
    }


__all__ = [
    "ActivityAxisWeightedSmoothL1Loss",
    "SmoothL1PerAxisLoss",
    "compute_dataset_weighting_diagnostics",
]
