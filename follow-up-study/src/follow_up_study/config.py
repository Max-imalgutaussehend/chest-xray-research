"""Project settings."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Settings of one experiment, defaults chosen for a 16 GB Apple Silicon Mac.

    `accumulation` counts images per optimizer update, so a larger `batch_size`
    changes the speed but not the method. `max_hours` = 0 means no time limit.
    """

    data_dir: Path = Path("../data")
    model_dir: Path = Path("../data/models/openthai-systemone-vision")
    output_dir: Path = Path("outputs")
    image_size: int = 320
    dtype: str = "bfloat16"
    strategy: str = "vision"
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_learning_rate: float = 2e-4
    head_learning_rate: float = 5e-4
    weight_decay: float = 0.01
    epochs: int = 3
    accumulation: int = 8
    batch_size: int = 1
    max_hours: float = 0.0
    val_fraction: float = 0.125
    seed: int = 42

    def __post_init__(self) -> None:
        if self.accumulation % self.batch_size:
            raise ValueError("accumulation must be a multiple of batch_size")

    @property
    def image_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def metadata_csv(self) -> Path:
        return self.data_dir / "Data_Entry_2017_v2020.csv"

    @property
    def train_val_list(self) -> Path:
        return self.data_dir / "train_val_list.txt"

    @property
    def test_list(self) -> Path:
        return self.data_dir / "test_list.txt"
