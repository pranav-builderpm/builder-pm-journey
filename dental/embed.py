"""Image embeddings from an ImageNet-pretrained classifier, plus the vector DB handle."""
import chromadb
from chromadb.config import Settings
from ultralytics import YOLO, settings

from paths import COLLECTION, VECTOR_DB

settings.update({"sync": False})
EMBEDDER = "yolo11m-cls.pt"
_model = None


def embed(images, batch=32):
    """Return one unit-length vector per PIL image."""
    global _model
    _model = _model or YOLO(EMBEDDER)
    vectors = []
    for start in range(0, len(images), batch):
        for v in _model.embed(images[start:start + batch], imgsz=224, verbose=False, device="cpu"):
            vectors.append((v / v.norm()).tolist())
    return vectors


def client():
    return chromadb.PersistentClient(path=str(VECTOR_DB),
                                     settings=Settings(anonymized_telemetry=False))


def collection():
    return client().get_collection(COLLECTION)
