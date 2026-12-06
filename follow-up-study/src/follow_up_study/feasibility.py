"""Checks that LoRA training on the image path really works."""

import tempfile
import time
from pathlib import Path

import torch
from PIL import Image

from follow_up_study.checkpoint import AdapterCheckpoint
from follow_up_study.config import Config
from follow_up_study.experiment import Experiment


class FeasibilityCheck:
    """Gradients, frozen base weights, adapter round trip and speed."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(self) -> dict:
        model = Experiment(self.config, "feasibility").build_model()
        parameters = model.trainable_parameters()
        frozen = {
            n: p.detach().clone()
            for n, p in model.network.named_parameters()
            if not p.requires_grad and "visual.blocks.0." in n
        }
        start = {n: p.detach().clone() for n, p in parameters.items()}
        image = Image.effect_noise((512, 512), 60)
        labels = torch.arange(len(model.findings)) % 2
        optimizer = torch.optim.AdamW(parameters.values(), lr=1e-3)

        model.network.train()
        losses, seconds = [], []
        for _ in range(6):
            started = time.time()
            loss = model.loss([image], labels[None])
            loss.backward()
            reached = [
                n
                for n, p in parameters.items()
                if "visual" in n and p.grad is not None and p.grad.abs().sum() > 0
            ]
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
            seconds.append(time.time() - started)

        before = model.probabilities([image])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = AdapterCheckpoint(Path(directory) / "adapter.safetensors")
            checkpoint.save(parameters)
            size = checkpoint.path.stat().st_size / 1e6
            trained = {n: p.detach().clone() for n, p in parameters.items()}
            with torch.no_grad():
                for name, parameter in parameters.items():
                    parameter.copy_(start[name])
            checkpoint.load(parameters)

        current = dict(model.network.named_parameters())
        return {
            "vision_tensors_with_gradient": len(reached),
            "trainable_parameters": sum(p.numel() for p in parameters.values()),
            "loss_first_to_last": (round(losses[0], 4), round(losses[-1], 4)),
            "frozen_vision_weights_unchanged": all(
                torch.equal(current[n], value) for n, value in frozen.items()
            ),
            "reload_restores_weights": all(
                torch.equal(parameters[n], value) for n, value in trained.items()
            ),
            "reload_max_probability_difference": float(
                (model.probabilities([image]) - before).abs().max()
            ),
            "seconds_per_training_image": round(sum(seconds[2:]) / 4, 2),
            "adapter_megabytes": round(size, 1),
        }
