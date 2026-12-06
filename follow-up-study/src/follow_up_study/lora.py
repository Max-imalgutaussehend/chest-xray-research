"""Which parts of the model are trained."""

from dataclasses import dataclass

import torch
from peft import LoraConfig, get_peft_model

VISION_LAYERS = r"visual\..*(qkv|attn\.proj|linear_fc1|linear_fc2)"
TEXT_LAYERS = r"model\.layers\.(1[6-9]|2[0-3])\.mlp\.(gate_proj|up_proj|down_proj)"

STRATEGIES: dict[str, str | None] = {
    "head": None,
    "vision": VISION_LAYERS,
    "vision_text": f"({VISION_LAYERS})|({TEXT_LAYERS})",
}


@dataclass(frozen=True)
class LoraStrategy:
    """LoRA adapters on the chosen layers; the answer head is always trained."""

    name: str = "vision"
    rank: int = 8
    alpha: int = 16

    def __post_init__(self) -> None:
        if self.name not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.name!r}, use {list(STRATEGIES)}")

    def apply(self, network: torch.nn.Module) -> torch.nn.Module:
        pattern = STRATEGIES[self.name]
        if pattern is not None:
            network = get_peft_model(
                network,
                LoraConfig(r=self.rank, lora_alpha=self.alpha, target_modules=pattern),
            )
        for name, parameter in network.named_parameters():
            if "slot_head" in name:
                parameter.data = parameter.data.float()
                parameter.requires_grad_(True)
        return network
