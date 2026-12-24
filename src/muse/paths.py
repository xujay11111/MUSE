from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    docs: Path
    metadata: Path
    sample_inputs: Path


def get_project_paths(root: str | Path | None = None) -> ProjectPaths:
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    return ProjectPaths(
        root=base,
        docs=base / "docs",
        metadata=base / "metadata",
        sample_inputs=base / "sample_inputs",
    )

