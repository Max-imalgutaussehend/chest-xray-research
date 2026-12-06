"""Script that runs inside a Kaggle kernel. `KaggleBundle` fills in the constants."""

import base64
import io
import os
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCES = "__SOURCES__"
LANES: list[list[list[str]]] = []
REQUIREMENTS: list[str] = []


class KaggleData:
    """Finds the ChestX-ray14 files of the attached dataset and links them
    into the layout the project expects, whatever the folder names are."""

    def __init__(self, source: Path, target: Path) -> None:
        self.source = source
        self.target = target

    def link(self) -> int:
        images = self.target / "images"
        images.mkdir(parents=True, exist_ok=True)
        count = 0
        for path in self.source.rglob("*.png"):
            link = images / path.name
            if not link.exists():
                link.symlink_to(path)
                count += 1
        self._link_file("Data_Entry_2017*.csv", "Data_Entry_2017_v2020.csv")
        self._link_file("train_val_list*.txt", "train_val_list.txt")
        self._link_file("test_list*.txt", "test_list.txt")
        return count

    def _link_file(self, pattern: str, name: str) -> None:
        found = sorted(self.source.rglob(pattern))
        if not found:
            raise FileNotFoundError(f"no {pattern} below {self.source}")
        link = self.target / name
        if not link.exists():
            link.symlink_to(found[-1])


class Lanes:
    """Runs command lists side by side, each on its own GPU."""

    def __init__(self, paths: list[str], environment: dict[str, str]) -> None:
        self.paths = paths
        self.environment = environment

    def command(self, arguments: list[str], gpu: int = 0) -> None:
        print(f">>> gpu {gpu}:", " ".join(arguments), flush=True)
        entry = "from follow_up_study.cli import main; main()"
        subprocess.run(
            [sys.executable, "-c", entry, *arguments, *self.paths],
            env={**self.environment, "CUDA_VISIBLE_DEVICES": str(gpu)},
            check=True,
        )

    def run(self, lanes: list[list[list[str]]]) -> None:
        def lane(gpu: int) -> None:
            for arguments in lanes[gpu]:
                self.command(arguments, gpu)

        with ThreadPoolExecutor(len(lanes)) as pool:
            list(pool.map(lane, range(len(lanes))))


def restore_outputs(source: Path, target: Path) -> list[Path]:
    """Copy run folders of an earlier kernel, found below `source`, to `target`."""
    restored = []
    for state in source.rglob("outputs/*/state.pt"):
        run = target / state.parent.name
        shutil.copytree(state.parent, run, dirs_exist_ok=True)
        restored.append(run)
    return restored


def main() -> None:
    work = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
    scratch = Path("/tmp/xray")
    code = scratch / "code"
    zipfile.ZipFile(io.BytesIO(base64.b64decode(SOURCES))).extractall(code)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *REQUIREMENTS], check=True
    )
    data = scratch / "data"
    linked = KaggleData(Path("/kaggle/input"), data).link()
    print(f"linked {linked} images", flush=True)
    for run in restore_outputs(Path("/kaggle/input"), work / "outputs"):
        print(f"continuing {run.name}", flush=True)

    lanes = Lanes(
        paths=[
            f"--data-dir={data}",
            f"--model-dir={scratch / 'model'}",
            f"--output-dir={work / 'outputs'}",
        ],
        environment={**os.environ, "PYTHONPATH": str(code), "PYTHONUNBUFFERED": "1"},
    )
    lanes.command(["download-model"])
    lanes.run(LANES)


if __name__ == "__main__":
    main()
