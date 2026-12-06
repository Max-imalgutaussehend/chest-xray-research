"""Tests that need neither the model weights nor the real dataset."""

import numpy as np
import pandas as pd
import pytest
import torch

from follow_up_study.checkpoint import AdapterCheckpoint
from follow_up_study.config import Config
from follow_up_study.data import OfficialSplit, subset
from follow_up_study.lora import LoraStrategy
from follow_up_study.metrics import FindingMetrics, PatientBootstrap
from follow_up_study.model_files import PinnedModel
from follow_up_study.synthetic import SyntheticDataset


@pytest.fixture
def splits(tmp_path):
    SyntheticDataset(tmp_path, train_count=80, test_count=20, size=64).create()
    return OfficialSplit(Config(data_dir=tmp_path)).load()


def test_no_patient_is_in_two_splits(splits):
    ids = [set(images.patient_ids) for images in splits.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_all_images_are_used_once(splits):
    assert sum(len(images) for images in splits.values()) == 100
    assert len(splits["test"]) == 20


def test_sample_has_image_and_fourteen_labels(splits):
    image, labels = splits["train"][0]
    assert image.size == (64, 64)
    assert labels.shape == (14,)
    assert splits["train"].missing_files() == 0


def test_smaller_subset_is_contained_in_larger_one(splits):
    small = subset(splits["train"], 5, seed=1).table["Image Index"]
    large = subset(splits["train"], 20, seed=1).table["Image Index"]
    assert set(small) <= set(large)


def test_metrics_of_a_perfect_ranking():
    labels = pd.DataFrame({"a": [0, 0, 1, 1], "b": [0, 0, 0, 0]})
    probabilities = pd.DataFrame({"a": [0.1, 0.2, 0.8, 0.9], "b": [0.1] * 4})
    metrics = FindingMetrics(labels, probabilities)
    assert metrics.mean_auroc() == 1.0
    assert np.isnan(metrics.table().loc["b", "auroc"])


def test_bootstrap_interval_of_a_perfect_ranking():
    labels = pd.DataFrame({"a": [0, 1] * 20})
    probabilities = labels * 0.8 + 0.1
    ids = pd.Series(np.arange(40) // 4)
    assert PatientBootstrap(rounds=50).interval(labels, probabilities, ids) == (1, 1)


def test_checkpoint_round_trip_and_mismatch(tmp_path):
    parameters = {"w": torch.nn.Parameter(torch.arange(3.0))}
    checkpoint = AdapterCheckpoint(tmp_path / "a.safetensors")
    checkpoint.save(parameters)
    with torch.no_grad():
        parameters["w"].zero_()
    checkpoint.load(parameters)
    assert parameters["w"].tolist() == [0, 1, 2]
    with pytest.raises(ValueError):
        checkpoint.load({"other": parameters["w"]})


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        LoraStrategy("everything")


def test_unreviewed_python_file_is_rejected(tmp_path):
    (tmp_path / "extra.py").write_text("")
    with pytest.raises(RuntimeError, match="unreviewed"):
        PinnedModel().verify(tmp_path)
