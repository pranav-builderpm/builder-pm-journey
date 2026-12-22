"""Shared locations inside the knowledge base."""
from pathlib import Path

KB = Path(__file__).resolve().parent.parent / "knowledge_base"
DATASET = KB / "dataset"
VECTOR_DB = KB / "vector_db"
MODEL = KB / "model" / "detector.pt"
CLASSES = ["cavity", "normal"]
COLLECTION = "dental"
KB.mkdir(exist_ok=True)
