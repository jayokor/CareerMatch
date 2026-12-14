"""File operations shared by the numbered project notebooks."""

import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def protect_completed_run(data: Path) -> None:
    """Stop development writers before they can replace artifacts from the final run."""
    models = data / "models"
    if (models / "notebook_v1/final_test_freeze_v1.json").exists() or (models / "final_notebook_v1_seed42").exists():
        raise FileExistsError(
            "Development outputs are frozen in this checkout. View the recorded results in notebook 07."
        )
