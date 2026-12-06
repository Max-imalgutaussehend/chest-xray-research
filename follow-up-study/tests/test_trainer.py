"""Resume must lead to the same weights as an uninterrupted run."""

from dataclasses import replace

import pytest
import torch

from follow_up_study import trainer as trainer_module
from follow_up_study.config import Config
from follow_up_study.data import OfficialSplit
from follow_up_study.synthetic import SyntheticDataset
from follow_up_study.trainer import Trainer


class TinyModel:
    """Stands in for the decision model: a linear layer on the mean pixel value."""

    def __init__(self):
        torch.manual_seed(0)
        self.network = torch.nn.ModuleDict({"slot_head": torch.nn.Linear(1, 14)})
        self.calls, self.fail_at = 0, None

    def trainable_parameters(self):
        return dict(self.network.named_parameters())

    def loss(self, images, labels):
        self.calls += 1
        if self.calls == self.fail_at:
            raise KeyboardInterrupt
        mean = torch.tensor([[sum(i.getextrema()) / 510] for i in images])
        logits = self.network["slot_head"](mean)
        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels.float()
        )


def test_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer_module, "SAVE_EVERY_UPDATES", 2)
    SyntheticDataset(tmp_path, train_count=40, test_count=4, size=64).create()
    config = replace(Config(data_dir=tmp_path), epochs=2, accumulation=4)
    parts = OfficialSplit(config).load()

    full = TinyModel()
    Trainer(full, config, tmp_path / "full").fit(parts["train"], parts["val"])

    broken = TinyModel()
    broken.fail_at = 20
    with pytest.raises(KeyboardInterrupt):
        Trainer(broken, config, tmp_path / "cut").fit(parts["train"], parts["val"])
    resumed = TinyModel()
    Trainer(resumed, config, tmp_path / "cut").fit(
        parts["train"], parts["val"], resume=True
    )

    for name, value in full.trainable_parameters().items():
        torch.testing.assert_close(value, resumed.trainable_parameters()[name])


def test_batch_size_does_not_change_the_result(tmp_path):
    SyntheticDataset(tmp_path, train_count=40, test_count=4, size=64).create()
    config = replace(Config(data_dir=tmp_path), epochs=1, accumulation=4)
    parts = OfficialSplit(config).load()
    weights = []
    for batch_size in (1, 4):
        model = TinyModel()
        run = tmp_path / str(batch_size)
        trainer = Trainer(model, replace(config, batch_size=batch_size), run)
        trainer.fit(parts["train"], parts["val"])
        weights.append(model.trainable_parameters())
    for name, value in weights[0].items():
        torch.testing.assert_close(value, weights[1][name])


def test_time_budget_stops_and_resume_finishes(tmp_path):
    SyntheticDataset(tmp_path, train_count=40, test_count=4, size=64).create()
    config = replace(Config(data_dir=tmp_path), epochs=1, accumulation=4)
    parts = OfficialSplit(config).load()
    stopped = Trainer(TinyModel(), replace(config, max_hours=1e-9), tmp_path / "run")
    assert stopped.fit(parts["train"], parts["val"]) == []
    assert stopped.progress.step == 4
    finished = Trainer(TinyModel(), config, tmp_path / "run")
    assert len(finished.fit(parts["train"], parts["val"], resume=True)) == 1
