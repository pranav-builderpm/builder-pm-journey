"""Train a small cavity detector on CPU and score it on the test split."""
import shutil
import tempfile
from pathlib import Path

from ultralytics import YOLO, settings

from paths import CLASSES, DATASET, MODEL

settings.update({"sync": False})  # no usage analytics

runs = Path(tempfile.gettempdir()) / "dental_runs"
result = YOLO("yolov8n.pt").train(
    data=str(DATASET / "data.yaml"), imgsz=416, epochs=40, batch=16, device="cpu",
    workers=4, seed=0, project=str(runs), name="detector", exist_ok=True, plots=False)
MODEL.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(result.save_dir / "weights" / "best.pt", MODEL)

test = YOLO(str(MODEL)).val(data=str(DATASET / "data.yaml"), split="test", imgsz=416,
                            device="cpu", project=str(runs), name="test", exist_ok=True,
                            plots=False)
for i, class_id in enumerate(test.box.ap_class_index):
    precision, recall, ap50, ap = test.box.class_result(i)
    print(f"TEST {CLASSES[class_id]}: precision {precision:.2f} recall {recall:.2f} mAP50 {ap50:.2f}")
