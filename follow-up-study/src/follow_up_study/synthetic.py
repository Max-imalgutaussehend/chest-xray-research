"""Artificial images in the ChestX-ray14 file layout, to test the whole pipeline."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

SYNTHETIC_FINDINGS = ("Cardiomegaly", "Mass", "Pneumothorax", "Effusion")


@dataclass(frozen=True)
class SyntheticDataset:
    """Writes images with four drawn "findings", each present independently.

    The shapes only mimic the position of the real findings. Success on them shows
    that training works, it says nothing about performance on real radiographs.
    """

    directory: Path
    train_count: int = 400
    test_count: int = 100
    size: int = 320
    prevalence: float = 0.4
    seed: int = 42

    def create(self) -> None:
        rng = np.random.default_rng(self.seed)
        (self.directory / "images").mkdir(parents=True, exist_ok=True)
        rows, lists = [], {"train_val_list.txt": [], "test_list.txt": []}
        for index in range(self.train_count + self.test_count):
            present = [f for f in SYNTHETIC_FINDINGS if rng.random() < self.prevalence]
            name = f"synthetic_{index:05d}.png"
            self._draw(present, rng).save(self.directory / "images" / name)
            rows.append(
                {
                    "Image Index": name,
                    "Finding Labels": "|".join(present) or "No Finding",
                    "Patient ID": index // 2,
                }
            )
            is_train = index < self.train_count
            lists["train_val_list.txt" if is_train else "test_list.txt"].append(name)
        pd.DataFrame(rows).to_csv(
            self.directory / "Data_Entry_2017_v2020.csv", index=False
        )
        for file_name, names in lists.items():
            (self.directory / file_name).write_text("\n".join(names) + "\n")

    def _draw(self, present: list[str], rng: np.random.Generator) -> Image.Image:
        s = self.size
        image = Image.new("L", (s, s), int(rng.integers(30, 60)))
        draw = ImageDraw.Draw(image)
        for left in (0.12, 0.56):
            draw.ellipse((left * s, 0.15 * s, (left + 0.32) * s, 0.8 * s), fill=90)
        width = 0.22 if "Cardiomegaly" not in present else 0.52
        draw.ellipse(
            ((0.5 - width / 2) * s, 0.52 * s, (0.5 + width / 2) * s, 0.8 * s), fill=170
        )
        if "Effusion" in present:
            draw.rectangle((0, 0.82 * s, s, s), fill=200)
        if "Mass" in present:
            x = rng.choice([0.2, 0.64]) * s + rng.integers(0, int(0.08 * s))
            y = rng.uniform(0.22, 0.38) * s
            draw.ellipse((x, y, x + 0.13 * s, y + 0.13 * s), fill=230)
        if "Pneumothorax" in present:
            x = rng.choice([0.02, 0.88]) * s
            draw.rectangle((x, 0.08 * s, x + 0.1 * s, 0.7 * s), fill=0)
        image = image.filter(ImageFilter.GaussianBlur(2))
        noise = rng.normal(0, 12, (s, s))
        return Image.fromarray(
            np.clip(np.asarray(image) + noise, 0, 255).astype("uint8")
        )
