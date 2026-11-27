# cv-dataset-utils

Small command-line tools I use when preparing object-detection datasets for YOLO-style training. Standard library only (no third-party packages), with unit tests.

| Tool | What it does |
|---|---|
| `voc_to_yolo` | Converts Pascal VOC XML boxes into YOLO label files (`class x_center y_center width height`, normalised). Classes are given on the command line; objects with other names are skipped. |
| `split_dataset` | Splits an `images/` + `labels/` dataset into train / val / test with a fixed seed, keeping each image with its label. Copies by default, `--move` to move. |
| `clean_labels` | Lists empty label files, labels without an image and images without a label. Deletes the empty and orphan labels only with `--delete`. |
| `event_ranges` | Reads `<frame><start>..</start><end>..</end></frame>` event annotations from video XML files and writes `start,end` frame ranges, trimming a margin from both ends to drop ambiguous transition frames. |

## Usage

Requires Python 3.8 or newer.

```bash
python -m cv_dataset_utils.voc_to_yolo --xml-dir annotations --out-dir labels --classes head helmet person
python -m cv_dataset_utils.split_dataset --images images --labels labels --out data --fractions 0.8 0.1 0.1 --seed 42
python -m cv_dataset_utils.clean_labels --images images --labels labels            # report only
python -m cv_dataset_utils.event_ranges --xml-dir video_xml --out-dir ranges --margin 10
```

## Tests

```bash
pip install pytest
python -m pytest -q
```

## Design notes

- Each tool keeps the parsing or splitting logic in a pure function (`voc_to_yolo_lines`, `split_names`, `inspect`, `event_ranges`) and a thin `main()` that does the file I/O, so the logic is easy to test.
- `split_dataset` sorts the file names before shuffling, so the same seed gives the same split on any operating system regardless of directory listing order.
- `clean_labels` never deletes images, and deletes labels only when asked.

## Origin

Cleaned-up rewrites of one-off scripts from earlier detection projects (originals in `rohit\Projects\Experiments\root_scripts` on the author's machine). No dataset files are included.
