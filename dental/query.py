"""Find the most similar labelled teeth or photos.

Usage: python dental/query.py <image file> [tooth|photo] [how many]
"""
import sys

from PIL import Image

from embed import collection, embed

if len(sys.argv) < 2:
    sys.exit(__doc__)
kind = sys.argv[2] if len(sys.argv) > 2 else "photo"
count = int(sys.argv[3]) if len(sys.argv) > 3 else 5
found = collection().query(query_embeddings=embed([Image.open(sys.argv[1]).convert("RGB")]),
                           n_results=count, where={"kind": kind})
for distance, meta in zip(found["distances"][0], found["metadatas"][0]):
    print(f"{1 - distance:.3f}  {meta['label']:7} {meta['split']:6} {meta['image']} {meta['box']}")
