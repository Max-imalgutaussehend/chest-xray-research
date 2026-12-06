"""One run from data to metrics."""

import json
import random
from dataclasses import asdict
from pathlib import Path

import torch
from chexnet_reproduction.metadata import PATHOLOGIES

from follow_up_study.checkpoint import AdapterCheckpoint
from follow_up_study.config import Config
from follow_up_study.data import OfficialSplit, XrayImages, subset
from follow_up_study.decision_model import FindingDecisionModel
from follow_up_study.lora import LoraStrategy
from follow_up_study.metrics import FindingMetrics, PatientBootstrap
from follow_up_study.predictor import Predictor
from follow_up_study.trainer import Trainer


class Experiment:
    """A named run: settings, splits and model, with results in one folder."""

    def __init__(self, config: Config, name: str) -> None:
        self.config = config
        self.run_dir = config.output_dir / name

    def splits(self, limits: dict[str, int | None]) -> dict[str, XrayImages]:
        parts = OfficialSplit(self.config).load()
        parts = {
            key: subset(images, limits.get(key), self.config.seed)
            for key, images in parts.items()
        }
        for key, images in parts.items():
            if missing := images.missing_files():
                raise FileNotFoundError(f"{missing} images of the {key} split missing")
        return parts

    def build_model(self) -> FindingDecisionModel:
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        model = FindingDecisionModel(self.config, PATHOLOGIES)
        model.apply_lora(
            LoraStrategy(
                self.config.strategy, self.config.lora_rank, self.config.lora_alpha
            )
        )
        return model

    def train(self, limits: dict[str, int | None], resume: bool = False) -> None:
        parts = self.splits(limits)
        self._save_settings(limits)
        model = self.build_model()
        Trainer(model, self.config, self.run_dir).fit(
            parts["train"], parts["val"], resume=resume
        )

    def evaluate(
        self,
        limits: dict[str, int | None],
        *,
        split: str = "test",
        untrained: bool = False,
    ) -> dict:
        """Score the best checkpoint, or the base model if `untrained` is set.

        Compare settings with `split="val"` and keep the test split for the end.
        """
        images = self.splits(limits)[split]
        model = self.build_model()
        if not untrained:
            AdapterCheckpoint(self.run_dir / "best.safetensors").load(
                model.trainable_parameters()
            )
        probabilities = Predictor(model).predict(images, split)
        label = "untrained" if untrained else "trained"
        return self.report(images, probabilities, f"{label}_{split}")

    def report(self, test: XrayImages, probabilities, label: str) -> dict:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        metrics = FindingMetrics(test.labels, probabilities)
        low, high = PatientBootstrap(seed=self.config.seed).interval(
            test.labels, probabilities, test.patient_ids
        )
        predictions = probabilities.copy()
        predictions.insert(0, "Image Index", test.table["Image Index"])
        predictions.to_csv(self.run_dir / f"predictions_{label}.csv", index=False)
        metrics.table().to_csv(self.run_dir / f"metrics_{label}.csv")
        summary = {
            "images": len(test),
            "mean_auroc": metrics.mean_auroc(),
            "mean_auroc_95ci": [low, high],
        }
        (self.run_dir / f"summary_{label}.json").write_text(
            json.dumps(summary, indent=2)
        )
        print(metrics.table().round(3).to_string())
        print(summary)
        return summary

    def _save_settings(self, limits: dict) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        settings = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(self.config).items()
        }
        (self.run_dir / "settings.json").write_text(
            json.dumps({**settings, "limits": limits}, indent=2)
        )
