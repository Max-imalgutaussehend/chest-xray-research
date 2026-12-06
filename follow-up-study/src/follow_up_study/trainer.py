"""Training loop with gradient accumulation, checkpoints and resume."""

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from follow_up_study.checkpoint import AdapterCheckpoint
from follow_up_study.config import Config
from follow_up_study.data import XrayImages
from follow_up_study.decision_model import FindingDecisionModel

SAVE_EVERY_UPDATES = 25


@dataclass
class TrainingProgress:
    """Where a run stands; `step` counts the images of the current epoch."""

    epoch: int = 0
    step: int = 0
    loss_sum: float = 0.0
    best_loss: float = float("inf")
    history: list = field(default_factory=list)

    def start_epoch(self, epoch: int) -> None:
        self.epoch, self.step, self.loss_sum = epoch, 0, 0.0


class Trainer:
    """Gradients are accumulated until `accumulation` images, then applied.

    On a 16 GB Mac batches larger than one are slower per image; on a CUDA GPU
    they are faster.
    """

    def __init__(self, model: FindingDecisionModel, config: Config, run_dir: Path):
        self.model = model
        self.config = config
        self.started = time.time()
        self.run_dir = run_dir
        self.best = AdapterCheckpoint(run_dir / "best.safetensors")
        self.state_file = run_dir / "state.pt"
        self.optimizer = self._build_optimizer()
        self.progress = TrainingProgress()
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, factor=0.1, patience=0
        )

    def _build_optimizer(self) -> torch.optim.Optimizer:
        parameters = self.model.trainable_parameters()
        head = [p for n, p in parameters.items() if "slot_head" in n]
        adapters = [p for n, p in parameters.items() if "slot_head" not in n]
        groups = [{"params": head, "lr": self.config.head_learning_rate}]
        if adapters:
            groups.append({"params": adapters, "lr": self.config.lora_learning_rate})
        return torch.optim.AdamW(groups, weight_decay=self.config.weight_decay)

    def fit(self, train: XrayImages, val: XrayImages, resume: bool = False) -> list:
        """Train for the configured epochs and keep the best validation checkpoint."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if resume and self.state_file.exists():
            self._restore()
        for epoch in range(self.progress.epoch, self.config.epochs):
            started = time.time()
            train_loss = self._train_epoch(train, epoch)
            if train_loss is None:
                print("time budget used up, continue with --resume", flush=True)
                break
            val_loss = self.evaluate_loss(val)
            self.scheduler.step(val_loss)
            self.progress.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "minutes": (time.time() - started) / 60,
                }
            )
            print(self.progress.history[-1], flush=True)
            if val_loss < self.progress.best_loss:
                self.progress.best_loss = val_loss
                self.best.save(self.model.trainable_parameters())
            self.progress.start_epoch(epoch + 1)
            self._save_state()
        return self.progress.history

    def _train_epoch(self, train: XrayImages, epoch: int) -> float | None:
        """Return the mean loss, or None if the time budget ended the epoch early."""
        rng = random.Random(self.config.seed + epoch)
        order = list(range(len(train)))
        rng.shuffle(order)
        flips = [rng.random() < 0.5 for _ in order]
        self.model.network.train()
        self.optimizer.zero_grad(set_to_none=True)
        size, batch = self.config.accumulation, self.config.batch_size
        starts = tqdm(
            range(self.progress.step, len(order), batch),
            desc=f"epoch {epoch}",
            mininterval=60,
        )
        for start in starts:
            end = min(start + batch, len(order))
            images, labels = train.batch(order[start:end])
            images = [
                image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else image
                for image, flip in zip(images, flips[start:end], strict=True)
            ]
            loss = self.model.loss(images, labels)
            window = min(size, len(order) - start // size * size)
            (loss * (end - start) / window).backward()
            self.progress.loss_sum += loss.item() * (end - start)
            if end % size and end < len(order):
                continue
            torch.nn.utils.clip_grad_norm_(
                self.model.trainable_parameters().values(), 1.0
            )
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.progress.step = end
            starts.set_postfix(loss=f"{self.progress.loss_sum / end:.4f}")
            if end < len(order) and self._out_of_time():
                self._save_state()
                return None
            if end % (size * SAVE_EVERY_UPDATES) == 0:
                self._save_state()
        return self.progress.loss_sum / len(order)

    def _out_of_time(self) -> bool:
        limit = self.config.max_hours * 3600
        return limit > 0 and time.time() - self.started > limit

    @torch.inference_mode()
    def evaluate_loss(self, images: XrayImages) -> float:
        self.model.network.eval()
        size, total = self.config.batch_size, 0.0
        for start in tqdm(
            range(0, len(images), size), desc="validation", mininterval=30
        ):
            indices = list(range(start, min(start + size, len(images))))
            total += self.model.loss(*images.batch(indices)).item() * len(indices)
        return total / len(images)

    def _save_state(self) -> None:
        """Weights, optimizer and position in one file, written atomically."""
        temporary = self.state_file.with_suffix(".tmp")
        torch.save(
            {
                "weights": {
                    name: value.detach().cpu()
                    for name, value in self.model.trainable_parameters().items()
                },
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "progress": asdict(self.progress),
            },
            temporary,
        )
        temporary.replace(self.state_file)
        (self.run_dir / "history.json").write_text(
            json.dumps(self.progress.history, indent=2)
        )

    def _restore(self) -> None:
        state = torch.load(self.state_file, weights_only=True)
        with torch.no_grad():
            for name, parameter in self.model.trainable_parameters().items():
                parameter.copy_(state["weights"][name])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.progress = TrainingProgress(**state["progress"])
