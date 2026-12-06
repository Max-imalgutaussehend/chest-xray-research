"""Run the model over a set of images."""

import pandas as pd
import torch
from tqdm import tqdm

from follow_up_study.data import XrayImages
from follow_up_study.decision_model import FindingDecisionModel


class Predictor:
    def __init__(self, model: FindingDecisionModel) -> None:
        self.model = model

    def predict(self, images: XrayImages, description: str = "predict") -> pd.DataFrame:
        """Return p(yes) for every image and finding."""
        size = self.model.config.batch_size
        rows = []
        for start in tqdm(
            range(0, len(images), size), desc=description, mininterval=30
        ):
            indices = list(range(start, min(start + size, len(images))))
            rows.append(self.model.probabilities(images.batch(indices)[0]))
        return pd.DataFrame(torch.cat(rows).numpy(), columns=list(self.model.findings))
