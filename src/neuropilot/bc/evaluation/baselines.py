"""Statistical baselines for Behavioral Cloning (BC-00A through BC-00D)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from neuropilot.bc.config import TARGET_ORDER


@dataclass(frozen=True)
class BaselineSpec:
    baseline_id: str
    name: str
    description: str
    executable_visual_policy: bool
    caveat: str


class NeutralBaseline:
    """BC-00A: Fixed neutral stick reference [0.5, 0.0, 0.0, 0.0].

    Note: throttle = 0.5 is the spring-centered gamepad stick reference, NOT zero power,
    physical equilibrium, or a hover guarantee.
    """

    spec = BaselineSpec(
        baseline_id="BC-00A",
        name="neutral_control",
        description="Comandos fixos de referencia central: throttle=0.5, yaw=0.0, pitch=0.0, roll=0.0.",
        executable_visual_policy=False,
        caveat=(
            "throttle=0.5 representa a referencia central do stick com mola do controle fisico, "
            "NAO ausencia de potencia, equilibrio fisico ou garantia de voo estacionario."
        ),
    )

    def __init__(self) -> None:
        self._vector = np.array([0.5, 0.0, 0.0, 0.0], dtype=np.float64)

    def fit(self, y_train: np.ndarray) -> "NeutralBaseline":
        # Fixed reference; validates shape only.
        yt = np.asarray(y_train, dtype=np.float64)
        if yt.ndim != 2 or yt.shape[1] != 4:
            raise ValueError(f"Expected y_train shape (N, 4), got {yt.shape}.")
        return self

    def predict(self, n_samples: int) -> np.ndarray:
        return np.tile(self._vector, (int(n_samples), 1))

    def parameters_dict(self) -> dict[str, Any]:
        return {
            "vector": {ax: float(self._vector[i]) for i, ax in enumerate(TARGET_ORDER)},
        }


class MeanBaseline:
    """BC-00B: Constant predictor outputting the per-axis mean computed strictly on train."""

    spec = BaselineSpec(
        baseline_id="BC-00B",
        name="train_mean",
        description="Previsao constante igual a media de cada eixo calculada exclusivamente no treino.",
        executable_visual_policy=False,
        caveat="Nao depende da observacao visual; minimiza MSE global sob preditor constante.",
    )

    def __init__(self) -> None:
        self._vector: np.ndarray | None = None

    def fit(self, y_train: np.ndarray) -> "MeanBaseline":
        yt = np.asarray(y_train, dtype=np.float64)
        if yt.ndim != 2 or yt.shape[1] != 4 or yt.shape[0] == 0:
            raise ValueError(f"Expected non-empty y_train shape (N, 4), got {yt.shape}.")
        self._vector = np.mean(yt, axis=0)
        return self

    def predict(self, n_samples: int) -> np.ndarray:
        if self._vector is None:
            raise RuntimeError("MeanBaseline must be fit() before predict().")
        return np.tile(self._vector, (int(n_samples), 1))

    def parameters_dict(self) -> dict[str, Any]:
        if self._vector is None:
            return {}
        return {
            "vector": {ax: round(float(self._vector[i]), 6) for i, ax in enumerate(TARGET_ORDER)},
        }


class MedianBaseline:
    """BC-00C: Constant predictor outputting the per-axis median computed strictly on train."""

    spec = BaselineSpec(
        baseline_id="BC-00C",
        name="train_median",
        description="Previsao constante igual a mediana de cada eixo calculada exclusivamente no treino.",
        executable_visual_policy=False,
        caveat="Nao depende da observacao visual; minimiza MAE global sob preditor constante.",
    )

    def __init__(self) -> None:
        self._vector: np.ndarray | None = None

    def fit(self, y_train: np.ndarray) -> "MedianBaseline":
        yt = np.asarray(y_train, dtype=np.float64)
        if yt.ndim != 2 or yt.shape[1] != 4 or yt.shape[0] == 0:
            raise ValueError(f"Expected non-empty y_train shape (N, 4), got {yt.shape}.")
        self._vector = np.median(yt, axis=0)
        return self

    def predict(self, n_samples: int) -> np.ndarray:
        if self._vector is None:
            raise RuntimeError("MedianBaseline must be fit() before predict().")
        return np.tile(self._vector, (int(n_samples), 1))

    def parameters_dict(self) -> dict[str, Any]:
        if self._vector is None:
            return {}
        return {
            "vector": {ax: round(float(self._vector[i]), 6) for i, ax in enumerate(TARGET_ORDER)},
        }


class PersistenceBaseline:
    """BC-00D: Causal lag-1 persistence baseline (predicts u_t = u_{t-1} within each continuous segment).

    Diagnostic reference for temporal autocorrelation only — NOT an executable visual policy.
    Strictly enforces:
    - Independent sessions and continuous segments (never crosses cuts or sessions).
    - Strictly increasing real `capture_ns` timestamps (no future observations).
    - First observation of every continuous segment is excluded from evaluation.
    """

    spec = BaselineSpec(
        baseline_id="BC-00D",
        name="persistence",
        description="Utiliza o comando humano imediatamente anterior (t-1) dentro do mesmo segmento continuo.",
        executable_visual_policy=False,
        caveat=(
            "Referencia diagnostica de autocorrelacao temporal (utiliza o comando humano anterior), "
            "NAO uma politica visual executavel em voo autonomo em loop fechado."
        ),
    )

    def predict_aligned(
        self,
        y_eval: np.ndarray,
        *,
        session_ids: Sequence[str],
        segment_ids: Sequence[int],
        capture_ns: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(aligned_indices, y_true_aligned, y_pred_aligned)` respecting segment boundaries.

        Rows are grouped by `(session_id, segment_id)` and verified to be in strictly increasing
        `capture_ns` order. The first row of each segment is excluded.
        """
        ye = np.asarray(y_eval, dtype=np.float64)
        n = int(ye.shape[0])
        if ye.ndim != 2 or ye.shape[1] != 4:
            raise ValueError(f"Expected y_eval shape (N, 4), got {ye.shape}.")
        if not (len(session_ids) == len(segment_ids) == len(capture_ns) == n):
            raise ValueError("session_ids, segment_ids, capture_ns must all have length N.")

        # Group indices by (session_id, segment_id) preserving deterministic order.
        grouped: dict[tuple[str, int], list[int]] = {}
        for idx in range(n):
            key = (str(session_ids[idx]), int(segment_ids[idx]))
            grouped.setdefault(key, []).append(idx)

        aligned_indices: list[int] = []
        y_true_list: list[np.ndarray] = []
        y_pred_list: list[np.ndarray] = []

        for key in sorted(grouped.keys()):
            idxs = grouped[key]
            # Sort strictly by real capture_ns inside the segment to guarantee causality.
            idxs.sort(key=lambda i: int(capture_ns[i]))
            for pos in range(1, len(idxs)):
                prev_i = idxs[pos - 1]
                curr_i = idxs[pos]
                if int(capture_ns[curr_i]) <= int(capture_ns[prev_i]):
                    raise ValueError(
                        f"Non-increasing capture_ns in persistence baseline for {key}: "
                        f"{capture_ns[curr_i]} <= {capture_ns[prev_i]}"
                    )
                aligned_indices.append(curr_i)
                y_true_list.append(ye[curr_i])
                y_pred_list.append(ye[prev_i])

        if not aligned_indices:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0, 4), dtype=np.float64),
                np.empty((0, 4), dtype=np.float64),
            )
        return (
            np.asarray(aligned_indices, dtype=np.int64),
            np.vstack(y_true_list),
            np.vstack(y_pred_list),
        )
