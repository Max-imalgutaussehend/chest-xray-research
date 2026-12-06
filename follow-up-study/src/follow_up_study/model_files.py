"""Download and integrity check of the base model."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path

from huggingface_hub import snapshot_download


class PinnedModel:
    """One reviewed revision of the base model.

    Loading the model executes Python files from its repository, so every file
    is compared with the hash of the reviewed version before it is used.
    """

    def __init__(self) -> None:
        manifest = files("follow_up_study").joinpath("pinned_model.json")
        pin = json.loads(manifest.read_text())
        self.repo_id: str = pin["repo_id"]
        self.revision: str = pin["revision"]
        self.hashes: dict[str, str] = pin["sha256"]

    def download(self, target: Path) -> None:
        snapshot_download(
            self.repo_id,
            revision=self.revision,
            local_dir=target,
            allow_patterns=list(self.hashes),
        )
        self.verify(target)

    def verify(self, directory: Path, *, weights: bool = True) -> None:
        """Raise if a file is missing, changed, or an unknown Python file appeared."""
        unknown = {path.name for path in directory.glob("*.py")} - set(self.hashes)
        if unknown:
            raise RuntimeError(f"unreviewed Python files in {directory}: {unknown}")
        for name, expected in self.hashes.items():
            if not weights and name.endswith(".safetensors"):
                continue
            if self._sha256(directory / name) != expected:
                raise RuntimeError(f"{name} differs from the reviewed revision")

    @staticmethod
    def _sha256(path: Path) -> str:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
