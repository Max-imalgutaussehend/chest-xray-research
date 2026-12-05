"""Access to the ChestX-ray14 metadata."""

from pathlib import Path

import pandas as pd

PATHOLOGIES: tuple[str, ...] = (
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
)


class Metadata:
    """The label table of ChestX-ray14, one row per image."""

    def __init__(self, csv_path: Path) -> None:
        self.table = self._add_label_columns(pd.read_csv(csv_path))

    def __len__(self) -> int:
        return len(self.table)

    @property
    def patient_count(self) -> int:
        return self.table["Patient ID"].nunique()

    @staticmethod
    def _add_label_columns(table: pd.DataFrame) -> pd.DataFrame:
        """Add one 0/1 column per pathology."""
        dummies = table["Finding Labels"].str.get_dummies(sep="|")
        labels = dummies.reindex(columns=list(PATHOLOGIES), fill_value=0)
        return table.join(labels)
    