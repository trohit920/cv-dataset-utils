"""Extract event frame ranges from video-annotation XML files and trim a safety margin from each end.

Expected XML layout (used by several CCTV action datasets):
    <annotation> ... <frame><start>120</start><end>480</end></frame> ... </annotation>
Output: one text file per XML with `start,end` per line, after trimming `margin` frames on both sides,
which removes the ambiguous transition frames at the edges of an event. Ranges that become empty are dropped.
"""

import argparse
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple

LOGGER = logging.getLogger("event_ranges")
DEFAULT_MARGIN = 10


def event_ranges(xml_text: str, margin: int = DEFAULT_MARGIN) -> List[Tuple[int, int]]:
    """Return (start + margin, end - margin) for every <frame> element with a non-empty result."""
    ranges = []
    for frame in ET.fromstring(xml_text).iter("frame"):
        start_text, end_text = frame.findtext("start"), frame.findtext("end")
        if start_text is None or end_text is None:
            continue
        start, end = int(start_text) + margin, int(end_text) - margin
        if start <= end:
            ranges.append((start, end))
    return ranges


def main(argv: Optional[List[str]] = None) -> None:
    """CLI: event_ranges --xml-dir annotations --out-dir ranges --margin 10."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--margin", type=int, default=DEFAULT_MARGIN, help="frames to trim at each end")
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for xml_path in sorted(args.xml_dir.glob("*.xml")):
        ranges = event_ranges(xml_path.read_text(encoding="utf8"), args.margin)
        lines = [f"{start},{end}" for start, end in ranges]
        (args.out_dir / f"{xml_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        LOGGER.info("%s: %d ranges", xml_path.name, len(ranges))


if __name__ == "__main__":
    main()
