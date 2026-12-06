"""Training speed per image for several batch sizes."""

import time

import torch
from PIL import Image

from follow_up_study.config import Config
from follow_up_study.experiment import Experiment


class BatchBenchmark:
    def __init__(self, config: Config, sizes: tuple[int, ...] = (1, 4, 8, 16, 32)):
        self.config = config
        self.sizes = sizes

    def run(self) -> dict[int, float]:
        """Return seconds per image; stops at the first size without enough memory."""
        model = Experiment(self.config, "benchmark").build_model()
        model.network.train()
        results = {}
        for size in self.sizes:
            images = [Image.effect_noise((1024, 1024), 60) for _ in range(size)]
            labels = torch.zeros((size, len(model.findings)))
            try:
                for repeat in range(5):
                    if repeat == 2:
                        started = time.time()
                    model.loss(images, labels).backward()
                    model.network.zero_grad(set_to_none=True)
            except torch.OutOfMemoryError:
                print(f"batch {size}: out of memory", flush=True)
                break
            results[size] = (time.time() - started) / 3 / size
            print(f"batch {size}: {results[size]:.3f} s per image", flush=True)
        return results
