"""Randomly split a YOLO-style dataset (images/ + labels/) into train / val / test folders.

The split is reproducible (fixed seed) and keeps every image together with its label file.
Files are copied by default; use --move to move them instead.
"""

import argparse
import logging
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

LOGGER = logging.getLogger("split_dataset")
SEED = 42
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
SPLIT_NAMES = ("train", "val", "test")


def split_names(stems: Sequence[str], fractions: Sequence[float], seed: int = SEED) -> Dict[str, List[str]]:
    """Shuffle stems with a fixed seed and cut them into train/val/test by the given fractions."""
    if len(fractions) != len(SPLIT_NAMES) or abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must be three numbers that sum to 1")
    shuffled = sorted(stems)
    random.Random(seed).shuffle(shuffled)
    n_train = int(round(fractions[0] * len(shuffled)))
    n_val = int(round(fractions[1] * len(shuffled)))
    return {"train": shuffled[:n_train], "val": shuffled[n_train:n_train + n_val],
            "test": shuffled[n_train + n_val:]}


def find_pairs(images_dir: Path, labels_dir: Path) -> Dict[str, Path]:
    """Map stem -> image path for images that have a matching .txt label."""
    pairs = {}
    for image in images_dir.iterdir():
        if image.suffix.lower() in IMAGE_SUFFIXES and (labels_dir / f"{image.stem}.txt").exists():
            pairs[image.stem] = image
    return pairs


def write_split(pairs: Dict[str, Path], labels_dir: Path, splits: Dict[str, List[str]],
                out_root: Path, move: bool) -> None:
    """Copy or move each image/label pair into out_root/<split>/{images,labels}."""
    transfer = shutil.move if move else shutil.copy2
    for split, stems in splits.items():
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (out_root / split / "labels").mkdir(parents=True, exist_ok=True)
        for stem in stems:
            transfer(str(pairs[stem]), str(out_root / split / "images" / pairs[stem].name))
            transfer(str(labels_dir / f"{stem}.txt"), str(out_root / split / "labels" / f"{stem}.txt"))
        LOGGER.info("%s: %d pairs", split, len(stems))


def main(argv: Optional[List[str]] = None) -> None:
    """CLI: split_dataset --images images --labels labels --out data --fractions 0.8 0.1 0.1."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fractions", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--move", action="store_true", help="move files instead of copying")
    args = parser.parse_args(argv)
    pairs = find_pairs(args.images, args.labels)
    write_split(pairs, args.labels, split_names(list(pairs), args.fractions, args.seed), args.out, args.move)


if __name__ == "__main__":
    main()
