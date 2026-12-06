"""Patient-wise train/validation/test split."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PatientSplitter:
    """Random split in which every patient belongs to exactly one set."""

    train_fraction: float = 0.7
    val_fraction: float = 0.1
    seed: int = 42

    def split_patients(self, patient_ids: pd.Series) -> tuple[pd.Series, ...]:
        """Return the train, validation and test patient IDs."""
        unique = pd.Series(patient_ids.unique())
        shuffled = unique.sample(frac=1, random_state=self.seed)
        train_end = round(len(shuffled) * self.train_fraction)
        val_end = train_end + round(len(shuffled) * self.val_fraction)
        return (
            shuffled.iloc[:train_end],
            shuffled.iloc[train_end:val_end],
            shuffled.iloc[val_end:],
        )