"""The generated kernel must carry the code and cope with unknown folder names."""

import base64
import io
import re
import zipfile

from follow_up_study.kaggle_bundle import JOBS, KaggleBundle
from follow_up_study.kaggle_runner import KaggleData, restore_outputs


def test_bundle_is_a_private_gpu_kernel_with_the_sources(tmp_path):
    KaggleBundle("someone", "stage1").write(tmp_path)
    script = (tmp_path / "run.py").read_text()
    compile(script, "run.py", "exec")
    encoded = re.search(r'^SOURCES = "([^"]+)"', script, re.MULTILINE).group(1)
    names = zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))).namelist()
    assert "follow_up_study/pinned_model.json" in names
    assert "chexnet_reproduction/metadata.py" in names
    assert KaggleBundle("someone").metadata()["is_private"] == "true"


def test_every_job_command_is_accepted_by_the_command_line():
    from follow_up_study.cli import CommandLine

    parser = CommandLine().parser
    for job in JOBS:
        for lane in KaggleBundle("someone", job, batch_size=8).commands():
            for command in lane:
                parser.parse_args([*command, "--model-dir=m", "--data-dir=d"])
    parser.parse_args(["download-model", "--model-dir=m"])


def test_dataset_files_are_found_in_nested_folders(tmp_path):
    source = tmp_path / "input" / "any" / "images_001" / "images"
    source.mkdir(parents=True)
    (source / "a.png").write_bytes(b"")
    for name in ("Data_Entry_2017.csv", "train_val_list.txt", "test_list.txt"):
        (tmp_path / "input" / "any" / name).write_text("")
    assert KaggleData(tmp_path / "input", tmp_path / "data").link() == 1
    assert (tmp_path / "data" / "Data_Entry_2017_v2020.csv").is_symlink()


def test_outputs_of_an_earlier_kernel_are_restored(tmp_path):
    run = tmp_path / "input" / "xray-lora-full-1" / "outputs" / "full"
    run.mkdir(parents=True)
    (run / "state.pt").write_bytes(b"state")
    restore_outputs(tmp_path / "input", tmp_path / "work")
    assert (tmp_path / "work" / "full" / "state.pt").read_bytes() == b"state"
