"""Convert Pascal VOC XML annotations to YOLO text labels.

YOLO format: one line per object, `class_id x_center y_center width height`, all normalised to [0, 1]
by the image width and height stored in the XML.
"""

import argparse
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

LOGGER = logging.getLogger("voc_to_yolo")
DECIMALS = 6


class AnnotationError(ValueError):
    """Raised when an XML file is missing required fields."""


def _number(node: ET.Element, tag: str) -> float:
    """Read a numeric child element or raise AnnotationError."""
    child = node.find(tag)
    if child is None or child.text is None:
        raise AnnotationError(f"missing <{tag}>")
    return float(child.text)


def voc_to_yolo_lines(xml_text: str, class_ids: Dict[str, int]) -> List[str]:
    """Return YOLO label lines for one VOC XML document; objects with unknown names are skipped."""
    root = ET.fromstring(xml_text)
    size = root.find("size")
    if size is None:
        raise AnnotationError("missing <size>")
    width, height = _number(size, "width"), _number(size, "height")
    if width <= 0 or height <= 0:
        raise AnnotationError("image size must be positive")
    lines = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        box = obj.find("bndbox")
        if name not in class_ids or box is None:
            continue
        xmin, ymin = _number(box, "xmin"), _number(box, "ymin")
        xmax, ymax = _number(box, "xmax"), _number(box, "ymax")
        values = ((xmin + xmax) / 2 / width, (ymin + ymax) / 2 / height,
                  (xmax - xmin) / width, (ymax - ymin) / height)
        lines.append(" ".join([str(class_ids[name])] + [f"{v:.{DECIMALS}f}" for v in values]))
    return lines


def convert_folder(xml_dir: Path, out_dir: Path, class_ids: Dict[str, int]) -> int:
    """Convert every *.xml in xml_dir into out_dir/<stem>.txt; returns the number of files written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for xml_path in sorted(xml_dir.glob("*.xml")):
        try:
            lines = voc_to_yolo_lines(xml_path.read_text(encoding="utf8"), class_ids)
        except (AnnotationError, ET.ParseError) as error:
            LOGGER.warning("skip %s: %s", xml_path.name, error)
            continue
        (out_dir / f"{xml_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        written += 1
    return written


def main(argv: Optional[List[str]] = None) -> None:
    """CLI: voc_to_yolo --xml-dir annotations --out-dir labels --classes helmet head person."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", required=True, help="class names; id = position in this list")
    args = parser.parse_args(argv)
    count = convert_folder(args.xml_dir, args.out_dir, {name: i for i, name in enumerate(args.classes)})
    LOGGER.info("wrote %d label files to %s", count, args.out_dir)


if __name__ == "__main__":
    main()
