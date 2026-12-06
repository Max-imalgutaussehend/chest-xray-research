"""Ranking and calibration metrics per finding."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


class FindingMetrics:
    """AUROC, AUPRC, Brier score and calibration error of predicted probabilities."""

    def __init__(self, labels: pd.DataFrame, probabilities: pd.DataFrame) -> None:
        if list(labels.columns) != list(probabilities.columns):
            raise ValueError("labels and probabilities need the same findings")
        self.labels = labels.to_numpy()
        self.probabilities = probabilities.to_numpy()
        self.findings = list(labels.columns)

    def table(self) -> pd.DataFrame:
        """One row per finding; ranking metrics are NaN if only one class occurs."""
        rows = []
        for column, name in enumerate(self.findings):
            y, p = self.labels[:, column], self.probabilities[:, column]
            both = 0 < y.sum() < len(y)
            rows.append(
                {
                    "finding": name,
                    "positives": int(y.sum()),
                    "auroc": roc_auc_score(y, p) if both else np.nan,
                    "auprc": average_precision_score(y, p) if both else np.nan,
                    "brier": float(np.mean((p - y) ** 2)),
                    "ece": self.expected_calibration_error(y, p),
                }
            )
        return pd.DataFrame(rows).set_index("finding")

    def mean_auroc(self) -> float:
        return float(self.table()["auroc"].mean())

    @staticmethod
    def expected_calibration_error(
        y: np.ndarray, p: np.ndarray, bins: int = 15
    ) -> float:
        index = np.minimum((p * bins).astype(int), bins - 1)
        error = 0.0
        for b in np.unique(index):
            inside = index == b
            error += inside.mean() * abs(p[inside].mean() - y[inside].mean())
        return float(error)


class PatientBootstrap:
    """Confidence interval of the mean AUROC, resampling patients, not images."""

    def __init__(self, rounds: int = 1000, seed: int = 42) -> None:
        self.rounds = rounds
        self.seed = seed

    def interval(
        self,
        labels: pd.DataFrame,
        probabilities: pd.DataFrame,
        patient_ids: pd.Series,
    ) -> tuple[float, float]:
        rng = np.random.default_rng(self.seed)
        groups = list(
            patient_ids.reset_index(drop=True)
            .groupby(patient_ids.to_numpy())
            .indices.values()
        )
        means = []
        for _ in range(self.rounds):
            drawn = rng.integers(0, len(groups), len(groups))
            rows = np.concatenate([groups[i] for i in drawn])
            means.append(
                FindingMetrics(labels.iloc[rows], probabilities.iloc[rows]).mean_auroc()
            )
        low, high = np.nanpercentile(means, [2.5, 97.5])
        return float(low), float(high)
