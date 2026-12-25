"""Minimal model registry + experiment ledger: reproducible, versioned, auditable.

Every training run writes an immutable directory `<root>/<model>/<version>/` holding the artefact and a `meta.json`
with the data hash, code revision, parameters and metrics, appends one line to `<root>/runs.jsonl`, and (optionally)
mirrors the run to MLflow when `mlflow` is installed and `MLFLOW_TRACKING_URI` is set. `latest.json` is the promoted
pointer; promotion is a separate, explicit step so a bad retrain never silently replaces a good model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def sha256_files(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))  # same hash on Windows and Linux checkouts
    return h.hexdigest()


def git_revision() -> str:
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            check=False,  # noqa: S607
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass(frozen=True)
class ModelVersion:
    name: str
    version: str
    path: Path
    meta: dict[str, Any]


class ModelRegistry:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @staticmethod
    def version_for(data_hash: str, params: dict[str, Any], seed: int) -> str:
        """Content hash of (data, params, seed): the same inputs always yield the same version id."""
        key = json.dumps({"d": data_hash, "p": params, "s": seed}, sort_keys=True).encode()
        return hashlib.sha256(key).hexdigest()[:10]

    def register(
        self,
        name: str,
        artefact: dict[str, Any],
        *,
        data_hash: str,
        params: dict[str, Any],
        metrics: dict[str, Any],
        seed: int,
    ) -> ModelVersion:
        version = ModelRegistry.version_for(data_hash, params, seed)
        directory = self.root / name / version
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": name,
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_revision": git_revision(),
            "data_sha256": data_hash,
            "params": params,
            "seed": seed,
            "metrics": metrics,
        }
        (directory / "model.json").write_text(json.dumps(artefact, indent=2, sort_keys=True), encoding="utf-8")
        (directory / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        with open(self.root / "runs.jsonl", "a", encoding="utf-8") as ledger:
            ledger.write(json.dumps(meta, sort_keys=True) + "\n")
        self._mirror_to_mlflow(meta, directory)
        return ModelVersion(name, version, directory, meta)

    def promote(self, mv: ModelVersion) -> None:
        pointer = self.root / mv.name / "latest.json"
        pointer.write_text(json.dumps({"version": mv.version, "promoted_at": mv.meta["created_at"]}), encoding="utf-8")

    def latest(self, name: str) -> ModelVersion | None:
        pointer = self.root / name / "latest.json"
        if not pointer.exists():
            return None
        version = json.loads(pointer.read_text(encoding="utf-8"))["version"]
        return self.get(name, version)

    def get(self, name: str, version: str) -> ModelVersion:
        directory = self.root / name / version
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        return ModelVersion(name, version, directory, meta)

    @staticmethod
    def _mirror_to_mlflow(meta: dict[str, Any], directory: Path) -> None:
        if not os.environ.get("MLFLOW_TRACKING_URI"):
            return
        try:
            import mlflow
        except ImportError:
            log.warning("MLFLOW_TRACKING_URI is set but mlflow is not installed (pip install '.[mlflow]')")
            return
        mlflow.set_experiment(meta["name"])
        with mlflow.start_run(run_name=meta["version"]):
            mlflow.log_params({**{k: str(v) for k, v in meta["params"].items()}, "seed": meta["seed"]})
            mlflow.set_tags({"git_revision": meta["git_revision"], "data_sha256": meta["data_sha256"]})
            mlflow.log_metrics({k: v for k, v in meta["metrics"].items() if isinstance(v, (int, float))})
            mlflow.log_artifacts(str(directory))
