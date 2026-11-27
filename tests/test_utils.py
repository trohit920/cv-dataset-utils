"""Unit tests for the dataset utilities (pure functions plus small temp-folder cases)."""

import pytest

from cv_dataset_utils.clean_labels import inspect
from cv_dataset_utils.event_ranges import event_ranges
from cv_dataset_utils.split_dataset import split_names
from cv_dataset_utils.voc_to_yolo import AnnotationError, voc_to_yolo_lines

VOC_XML = """<annotation><size><width>200</width><height>100</height></size>
<object><name>helmet</name><bndbox><xmin>50</xmin><ymin>25</ymin><xmax>150</xmax><ymax>75</ymax></bndbox></object>
<object><name>unknown</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>
</annotation>"""


def test_voc_to_yolo_normalises_and_skips_unknown_classes():
    assert voc_to_yolo_lines(VOC_XML, {"head": 0, "helmet": 1}) == ["1 0.500000 0.500000 0.500000 0.500000"]


def test_voc_to_yolo_requires_size():
    with pytest.raises(AnnotationError):
        voc_to_yolo_lines("<annotation></annotation>", {"helmet": 0})


@pytest.mark.parametrize("margin, expected", [
    (0, [(100, 200), (300, 305)]),
    (10, [(110, 190)]),          # the short second event disappears
])
def test_event_ranges(margin, expected):
    xml = ("<annotation><frame><start>100</start><end>200</end></frame>"
           "<frame><start>300</start><end>305</end></frame></annotation>")
    assert event_ranges(xml, margin) == expected


def test_split_is_reproducible_and_complete():
    stems = [f"img{i:03d}" for i in range(100)]
    first, second = split_names(stems, [0.8, 0.1, 0.1]), split_names(list(reversed(stems)), [0.8, 0.1, 0.1])
    assert first == second
    assert [len(first[k]) for k in ("train", "val", "test")] == [80, 10, 10]
    assert sorted(first["train"] + first["val"] + first["test"]) == stems


def test_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        split_names(["a"], [0.5, 0.5, 0.5])


def test_inspect_finds_empty_and_orphan_files(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for name in ("a.jpg", "b.jpg"):
        (images / name).write_bytes(b"x")
    (labels / "a.txt").write_text("")
    (labels / "c.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    found = inspect(images, labels)
    assert [p.name for p in found.empty_labels] == ["a.txt"]
    assert [p.name for p in found.labels_without_image] == ["c.txt"]
    assert [p.name for p in found.images_without_label] == ["b.jpg"]
