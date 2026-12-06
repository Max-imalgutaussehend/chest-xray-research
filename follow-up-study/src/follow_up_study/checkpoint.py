"""Save and load only the trained weights."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


class AdapterCheckpoint:
    """The trainable tensors of a model, a few megabytes instead of the full model."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def save(self, parameters: dict[str, torch.nn.Parameter]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            name: value.detach().cpu().contiguous()
            for name, value in parameters.items()
        }
        temporary = self.path.with_suffix(".tmp")
        save_file(tensors, temporary)
        temporary.replace(self.path)

    def load(self, parameters: dict[str, torch.nn.Parameter]) -> None:
        tensors = load_file(self.path)
        if tensors.keys() != parameters.keys():
            raise ValueError(f"{self.path} was trained with another strategy or rank")
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(tensors[name])
