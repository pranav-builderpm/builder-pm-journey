# Dental knowledge base

Cavity data only. A practice baseline, not a diagnostic tool.

## Contents

| Path | What it is | In git |
|---|---|---|
| `manifest.csv` | Which split and photo group each image is in | yes |
| `chunks.csv` | One row per chunk: id, kind, split, label, image, crop box | yes |
| `dataset/` | Re-split images and YOLO labels | yes |
| `vector_db/` | Chroma database, HNSW index, cosine distance | yes |
| `model/detector.pt` | Trained YOLOv8n cavity detector | yes |

Chunks: each whole photo (418) and each labelled tooth with a little context.
Embeddings: 512 numbers per chunk from an ImageNet classifier (`yolo11m-cls`).
Search takes an image as input, not text.

## Rebuild

```bash
pip install -r dental/requirements.txt
python dental/prepare_splits.py "<path to Cavity Dataset>"
python dental/train.py
python dental/build_kb.py
python dental/query.py <image> [photo|tooth] [count]
```

## Baseline results (test split, 62 images, 840 teeth)

| Check | Result |
|---|---|
| Detector, cavity | precision 0.65, recall 0.66, mAP50 0.69 |
| Detector, normal | precision 0.73, recall 0.77, mAP50 0.79 |
| Nearest-neighbour labelling of teeth | accuracy 0.70 (majority guess 0.60), cavity recall 0.47 |

## Limits

- Some labels conflict or look doubtful; no dentist has reviewed them.
- Healthy photos are mostly smiling portraits, unhealthy ones mostly close-ups.
- Copies were grouped by image hash, so heavily cropped copies could be missed.

## Source

"cavity" dataset by CAV-TEE Research Team, stated licence CC BY 4.0, supplied
through Roboflow. Some photos carry stock-library watermarks, so check rights
before publishing or commercial use. Ultralytics is AGPL-3.0 licensed.
