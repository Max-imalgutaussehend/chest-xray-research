"""Images, labels and the official NIH split."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from chexnet_reproduction.metadata import PATHOLOGIES, Metadata
from chexnet_reproduction.split import PatientSplitter
from PIL import Image

from follow_up_study.config import Config

SPLITS = ("train", "val", "test")
_LOADERS = ThreadPoolExecutor(max_workers=4)


class XrayImages:
    """The images of one split together with their 14 labels."""

    def __init__(self, table: pd.DataFrame, image_dir: Path) -> None:
        self.table = table.reset_index(drop=True)
        self.image_dir = image_dir

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int) -> tuple[Image.Image, torch.Tensor]:
        row = self.table.iloc[index]
        with Image.open(self.image_dir / row["Image Index"]) as image:
            image.load()
        labels = torch.tensor([int(row[name]) for name in PATHOLOGIES])
        return image, labels

    def batch(self, indices: list[int]) -> tuple[list[Image.Image], torch.Tensor]:
        """Load several samples, decoding the image files in parallel."""
        images, labels = zip(*_LOADERS.map(self.__getitem__, indices), strict=True)
        return list(images), torch.stack(labels)

    @property
    def labels(self) -> pd.DataFrame:
        return self.table[list(PATHOLOGIES)]

    @property
    def patient_ids(self) -> pd.Series:
        return self.table["Patient ID"]

    def missing_files(self) -> int:
        return sum(
            not (self.image_dir / name).is_file() for name in self.table["Image Index"]
        )


@dataclass(frozen=True)
class OfficialSplit:
    """The NIH test list, and the NIH train/val list divided by patient."""

    config: Config

    def load(self) -> dict[str, XrayImages]:
        table = Metadata(self.config.metadata_csv).table
        train_val = self._listed(table, self.config.train_val_list)
        test = self._listed(table, self.config.test_list)
        splitter = PatientSplitter(
            train_fraction=1 - self.config.val_fraction,
            val_fraction=self.config.val_fraction,
            seed=self.config.seed,
        )
        train_ids, val_ids, rest = splitter.split_patients(train_val["Patient ID"])
        train_ids = pd.concat([train_ids, rest])
        tables = (
            train_val[train_val["Patient ID"].isin(train_ids)],
            train_val[train_val["Patient ID"].isin(val_ids)],
            test,
        )
        return {
            name: XrayImages(part, self.config.image_dir)
            for name, part in zip(SPLITS, tables, strict=True)
        }

    @staticmethod
    def _listed(table: pd.DataFrame, list_file: Path) -> pd.DataFrame:
        names = list_file.read_text().split()
        return table[table["Image Index"].isin(names)]


def subset(images: XrayImages, limit: int | None, seed: int) -> XrayImages:
    """A reproducible random sample; smaller limits are contained in larger ones."""
    if limit is None or limit >= len(images):
        return images
    shuffled = images.table.sample(frac=1, random_state=seed)
    return XrayImages(shuffled.head(limit), images.image_dir)
