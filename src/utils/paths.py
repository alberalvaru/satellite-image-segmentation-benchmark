# src/utils/paths.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class DataPaths:
    data_root: Path
    raw: Path
    raw_sn8: Path
    interim: Path
    interim_index: Path
    derived: Path

    def ensure_dirs(self) -> None:
        self.raw.mkdir(parents=True, exist_ok=True)
        self.interim.mkdir(parents=True, exist_ok=True)
        self.interim_index.mkdir(parents=True, exist_ok=True)
        self.derived.mkdir(parents=True, exist_ok=True)

    @property
    def master_index_csv(self) -> Path:
        return self.interim_index / "sn8_index.csv"


def get_data_paths(data_root: str | Path) -> DataPaths:
    data_root = Path(data_root).resolve()
    raw = data_root / "raw"
    interim = data_root / "interim"
    derived = data_root / "derived"

    # Supports both layouts:
    # 1) data/raw/sn8/...
    # 2) data/raw/spacenet/sn8/...
    cand1 = raw / "sn8"
    cand2 = raw / "spacenet" / "sn8"
    raw_sn8 = cand1 if cand1.exists() else cand2

    paths = DataPaths(
        data_root=data_root,
        raw=raw,
        raw_sn8=raw_sn8,
        interim=interim,
        interim_index=interim / "index",
        derived=derived,
    )
    paths.ensure_dirs()
    return paths
