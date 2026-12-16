"""Convert episode visuals and CSV metadata into PIWM's low-res dataset format.

Expected input layout::

    input_root/
    |-- train/
    |   |-- episode_0001_visuals.npz
    |   `-- *.csv
    `-- test/
        |-- episode_0002_visuals.npz
        `-- *.csv

The input root is also the full-resolution dataset root. This preserves the
``train/<filename>`` and ``test/<filename>`` IDs stored in each episode's info.
"""

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.dataset import Dataset  # noqa: E402
from data.episode import Episode  # noqa: E402


EPISODE_PATTERN = re.compile(r"episode_(\d+)_visuals\.npz$")
STATE_COLUMNS = (
    "lane_id",
    "target_speed",
    "obs_ttc",
    "presence",
    "x",
    "y",
    "vx",
    "vy",
    "heading",
    "cos_h",
    "sin_h",
    "cos_d",
    "sin_d",
    "long_off",
    "lat_off",
    "ang_off",
)
EGO_STATE_COLUMNS = ("x", "y", "vx", "vy", "heading")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_root",
        type=Path,
        help="Root containing train/ and test/ directories with .npz and .csv files",
    )
    parser.add_argument(
        "output_root",
        type=Path,
        help="Output directory for the low_res train/ and test/ datasets",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=30,
        help="Low-resolution observation height (default: 30)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=120,
        help="Low-resolution observation width (default: 120)",
    )
    return parser.parse_args()


def read_rows(csv_paths: Iterable[Path]) -> Dict[int, List[dict]]:
    rows_by_episode: Dict[int, List[dict]] = {}
    for csv_path in csv_paths:
        with csv_path.open(newline="") as file:
            for row in csv.DictReader(file):
                episode_id = int(row["episode"])
                rows_by_episode.setdefault(episode_id, []).append(row)

    for episode_id, rows in rows_by_episode.items():
        rows.sort(key=lambda row: int(row["step"]))
        expected_steps = list(range(len(rows)))
        actual_steps = [int(row["step"]) for row in rows]
        if actual_steps != expected_steps:
            raise ValueError(f"Episode {episode_id} does not have contiguous steps")
    return rows_by_episode


def numeric_columns(rows: List[dict], columns: Iterable[str]) -> torch.FloatTensor:
    return torch.tensor(
        [[float(row[column]) for column in columns] for row in rows],
        dtype=torch.float32,
    )


def make_episode(
    npz_path: Path,
    rows: List[dict],
    input_root: Path,
    output_size: tuple[int, int],
) -> Episode:
    with np.load(npz_path) as data:
        visuals = data["visuals"]

    if visuals.ndim != 4 or visuals.shape[-1] != 3:
        raise ValueError(f"{npz_path}: expected visuals [T, H, W, 3], got {visuals.shape}")
    if len(rows) != visuals.shape[0]:
        raise ValueError(
            f"{npz_path}: {visuals.shape[0]} visuals but {len(rows)} CSV rows"
        )

    obs = torch.from_numpy(visuals).permute(0, 3, 1, 2).float().div(255).mul(2).sub(1)
    obs = F.interpolate(obs, size=output_size, mode="bicubic", antialias=True)

    actions = torch.tensor([int(row["action"]) for row in rows], dtype=torch.long)
    if actions.min().item() < 0 or actions.max().item() >= 51:
        raise ValueError(f"{npz_path}: actions must be in [0, 50]")

    done = torch.tensor(
        [int(row["done"].lower() == "true") for row in rows], dtype=torch.uint8
    )
    crashed = torch.tensor(
        [int(row.get("crashed", "0") in ("1", "1.0", "true", "True")) for row in rows],
        dtype=torch.uint8,
    )

    relative_file_id = npz_path.relative_to(input_root).as_posix()
    states = numeric_columns(rows, STATE_COLUMNS)

    # Continuous TTC for latent TTC head (diamond-compatible info key)
    raw_ttc = states[:, STATE_COLUMNS.index("obs_ttc")].clone()
    raw_ttc = torch.where((raw_ttc < 0) | torch.isnan(raw_ttc), torch.full_like(raw_ttc, 5.0), raw_ttc)

    return Episode(
        obs=obs,
        act=actions,
        rew=torch.tensor([float(row["reward"]) for row in rows], dtype=torch.float32),
        end=torch.maximum(done, crashed),
        trunc=torch.zeros(len(rows), dtype=torch.uint8),
        info={
            "original_file_id": relative_file_id,
            "obs_ttc": raw_ttc,
        },
        states=states,
        ego_state=numeric_columns(rows, EGO_STATE_COLUMNS),
    )


def convert_split(
    split_dir: Path,
    output_root: Path,
    input_root: Path,
    output_size: tuple[int, int],
) -> None:
    npz_paths = sorted(split_dir.rglob("episode_*_visuals.npz"))
    if not npz_paths:
        raise ValueError(f"No episode .npz files found in {split_dir}")

    rows_by_episode = read_rows(sorted(split_dir.rglob("*.csv")))
    dataset = Dataset(output_root / split_dir.name, None, f"{split_dir.name}_dataset")

    for npz_path in npz_paths:
        match = EPISODE_PATTERN.search(npz_path.name)
        assert match is not None
        episode_id = int(match.group(1))
        if episode_id not in rows_by_episode:
            raise ValueError(f"No CSV rows found for {npz_path.name} (episode {episode_id})")
        dataset.add_episode(
            make_episode(npz_path, rows_by_episode[episode_id], input_root, output_size)
        )

    dataset.save_to_default_path()
    print(f"{split_dir.name}: converted {dataset.num_episodes} episodes ({dataset.num_steps} frames)")


def main() -> None:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    for split in ("train", "test"):
        split_dir = input_root / split
        if split_dir.is_dir():
            convert_split(split_dir, output_root, input_root, (args.height, args.width))
        else:
            print(f"Skipping missing split directory: {split_dir}")


if __name__ == "__main__":
    main()