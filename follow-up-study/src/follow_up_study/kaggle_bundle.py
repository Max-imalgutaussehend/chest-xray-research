"""Pack the project into a single private Kaggle script kernel."""

import base64
import io
import json
import zipfile
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import chexnet_reproduction

import follow_up_study

DATASET = "nih-chest-xrays/data"
PACKAGES = ("transformers", "peft", "huggingface-hub")
# A job is a list of lanes that run in parallel, one per GPU; a lane is a list of
# commands. "{batch}" is replaced by the chosen batch size.
BATCHED = ["--dtype", "float32", "--batch-size", "{batch}"]


def _stage1(strategy: str) -> list[list[str]]:
    shared = [strategy, "--strategy", strategy, *BATCHED]
    return [
        ["train", *shared, "--train-limit", "4000", "--val-limit", "500"],
        ["evaluate", *shared, "--split", "val", "--val-limit", "2000"],
    ]


JOBS: dict[str, list[list[list[str]]]] = {
    "check": [[["check", "--dtype", "float32"]]],
    "bench": [[["benchmark", "--dtype", "float32"]]],
    "smoke": [[
        ["train", "smoke", *BATCHED, "--epochs", "1",
         "--train-limit", "400", "--val-limit", "100"],
        ["evaluate", "smoke", *BATCHED, "--test-limit", "400"],
    ]],
    "stage1": [_stage1("vision"), _stage1("head")],
    "full": [[
        ["train", "full", *BATCHED, "--epochs", "2", "--val-limit", "3000",
         "--max-hours", "10.5", "--resume"],
    ]],
    "full-eval": [[["evaluate", "full", *BATCHED]]],
    "finish": [[
        ["train", "full", *BATCHED, "--epochs", "2", "--val-limit", "3000",
         "--resume"],
        ["evaluate", "full", *BATCHED],
    ]],
}  # fmt: skip


@dataclass(frozen=True)
class KaggleBundle:
    """Writes `run.py` and `kernel-metadata.json` for `kaggle kernels push`."""

    username: str
    job: str = "check"
    name: str | None = None
    previous: str | None = None
    batch_size: int = 1

    @property
    def slug(self) -> str:
        suffix = f"-{self.name}" if self.name else ""
        return f"xray-lora-{self.job}{suffix}"

    def commands(self) -> list[list[list[str]]]:
        return [
            [
                [part.replace("{batch}", str(self.batch_size)) for part in command]
                for command in lane
            ]
            for lane in JOBS[self.job]
        ]

    def write(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "run.py").write_text(self.script())
        (directory / "kernel-metadata.json").write_text(
            json.dumps(self.metadata(), indent=2)
        )
        return directory

    def metadata(self) -> dict:
        return {
            "id": f"{self.username}/{self.slug}",
            "title": self.slug,
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_internet": "true",
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [DATASET],
            "competition_sources": [],
            "kernel_sources": [self.previous] if self.previous else [],
            "model_sources": [],
        }

    def script(self) -> str:
        template = Path(follow_up_study.__file__).with_name("kaggle_runner.py")
        requirements = [f"{name}=={version(name)}" for name in PACKAGES]
        replacements = {
            'SOURCES = "__SOURCES__"': f'SOURCES = "{self._sources()}"',
            "LANES: list[list[list[str]]] = []": f"LANES = {self.commands()!r}",
            "REQUIREMENTS: list[str] = []": f"REQUIREMENTS = {requirements!r}",
        }
        text = template.read_text()
        for old, new in replacements.items():
            if text.count(old) != 1:
                raise RuntimeError(f"runner template has no unique {old!r}")
            text = text.replace(old, new)
        return text

    @staticmethod
    def _sources() -> str:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for package in (follow_up_study, chexnet_reproduction):
                root = Path(package.__file__).parent
                for path in sorted(root.glob("*")):
                    if path.suffix in (".py", ".json"):
                        archive.write(path, f"{root.name}/{path.name}")
        return base64.b64encode(buffer.getvalue()).decode()
