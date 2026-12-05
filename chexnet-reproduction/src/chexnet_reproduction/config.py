"""Project settings."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Settings of one experiment."""

    data_dir: Path = Path("../data")

    @property
    def metadata_csv(self) -> Path:
        return self.data_dir / "Data_Entry_2017_v2020.csv"