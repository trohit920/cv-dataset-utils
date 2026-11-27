"""Report (and optionally remove) problems in a YOLO dataset: empty label files and unpaired files.

Nothing is deleted unless --delete is given; by default the script only lists what it found.
"""

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

LOGGER = logging.getLogger("clean_labels")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class Findings:
    """Files that need attention."""

    empty_labels: List[Path] = field(default_factory=list)
    labels_without_image: List[Path] = field(default_factory=list)
    images_without_label: List[Path] = field(default_factory=list)


def inspect(images_dir: Path, labels_dir: Path) -> Findings:
    """Find empty label files, labels without an image and images without a label."""
    images = {p.stem: p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    labels = {p.stem: p for p in labels_dir.glob("*.txt")}
    findings = Findings()
    findings.empty_labels = sorted(p for p in labels.values() if p.stat().st_size == 0)
    findings.labels_without_image = sorted(labels[s] for s in labels.keys() - images.keys())
    findings.images_without_label = sorted(images[s] for s in images.keys() - labels.keys())
    return findings


def main(argv: Optional[List[str]] = None) -> None:
    """CLI: clean_labels --images images --labels labels [--delete]."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--delete", action="store_true", help="delete empty and orphan label files")
    args = parser.parse_args(argv)
    found = inspect(args.images, args.labels)
    LOGGER.info("empty labels: %d, labels without image: %d, images without label: %d",
                len(found.empty_labels), len(found.labels_without_image), len(found.images_without_label))
    if args.delete:
        for path in found.empty_labels + found.labels_without_image:
            path.unlink()
        LOGGER.info("deleted %d label files", len(found.empty_labels) + len(found.labels_without_image))


if __name__ == "__main__":
    main()
