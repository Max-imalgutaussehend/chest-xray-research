"""The image decision model with one yes/no question per finding."""

import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer, Qwen2VLImageProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from follow_up_study.config import Config
from follow_up_study.lora import LoraStrategy
from follow_up_study.model_files import PinnedModel

STATE = "Frontal chest X-ray."


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FindingDecisionModel:
    """Answers "is this finding visible?" for every finding in one forward pass."""

    def __init__(self, config: Config, findings: tuple[str, ...]) -> None:
        self.config = config
        self.findings = findings
        self.device = pick_device()
        PinnedModel().verify(config.model_dir)
        self.network = self._load_network(config.model_dir)
        self._build_formatter(config.model_dir)

    def _load_network(self, model_dir: Path) -> torch.nn.Module:
        network = AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
            local_files_only=True,
            dtype=getattr(torch, self.config.dtype),
        )
        if self.device.type != "cuda":
            self._remote("modeling.use_reference_kernels", model_dir)()
        network.requires_grad_(False)
        return network.to(self.device).eval()

    def _build_formatter(self, model_dir: Path) -> None:
        formatter_class = self._remote("formatting.Formatter", model_dir)
        module = sys.modules[formatter_class.__module__]
        self._collate = module.collate
        self._formatter = formatter_class(
            AutoTokenizer.from_pretrained(
                model_dir, trust_remote_code=True, local_files_only=True
            ),
            image_processor=Qwen2VLImageProcessor.from_pretrained(
                model_dir, local_files_only=True
            ),
            max_pixels=self.config.image_size**2,
        )
        self.questions = {
            name: module.Noul(
                instructions=f"Is {name.replace('_', ' ').lower()} visible?"
            )
            for name in self.findings
        }

    @staticmethod
    def _remote(reference: str, model_dir: Path):
        return get_class_from_dynamic_module(
            reference, str(model_dir), local_files_only=True, trust_remote_code=True
        )

    def apply_lora(self, strategy: LoraStrategy) -> None:
        self.network = strategy.apply(self.network)

    def encode(self, images: list[Image.Image]) -> dict[str, torch.Tensor]:
        """Turn images, each with all questions, into one batch of model inputs."""
        size = self.config.image_size
        encoded = []
        for image in images:
            square = image.convert("L").convert("RGB")
            square = square.resize((size, size), Image.BICUBIC)
            encoded.append(
                self._formatter.encode(
                    STATE, self.questions, images=[{"id": "xray", "image": square}]
                )
            )
        batch = self._collate(encoded, self.network.config.pad_token_id)
        batch.pop("labels")
        batch["pixel_values"] = batch["pixel_values"].to(
            getattr(torch, self.config.dtype)
        )
        return {key: value.to(self.device) for key, value in batch.items()}

    def logits(self, images: list[Image.Image]) -> torch.Tensor:
        """Return (images, findings, 2) logits for "no" and "yes"."""
        output = self.network(**self.encode(images), include_abstain=False)
        return output.logits[:, :, :2]

    def loss(self, images: list[Image.Image], labels: torch.Tensor) -> torch.Tensor:
        """Mean cross entropy over images and questions, unweighted as in CheXNet."""
        return torch.nn.functional.cross_entropy(
            self.logits(images).flatten(0, 1),
            labels.flatten().long().to(self.device),
        )

    @torch.inference_mode()
    def probabilities(self, images: list[Image.Image]) -> torch.Tensor:
        """Return (images, findings) values of p(yes)."""
        self.network.eval()
        return self.logits(images).softmax(-1)[:, :, 1].float().cpu()

    def trainable_parameters(self) -> dict[str, torch.nn.Parameter]:
        return {
            name: parameter
            for name, parameter in self.network.named_parameters()
            if parameter.requires_grad
        }
