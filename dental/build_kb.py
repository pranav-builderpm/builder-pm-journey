"""Chunk the images, embed the chunks and index them in a Chroma (HNSW) vector DB."""
import collections
import csv
import shutil

from PIL import Image

from embed import client, embed
from paths import CLASSES, COLLECTION, DATASET, KB, VECTOR_DB


def chunks():
    """Yield (id, picture, metadata): every whole photo and every labelled tooth."""
    for split in ("train", "valid", "test"):
        for path in sorted((DATASET / "images" / split).glob("*.jpg")):
            image = Image.open(path).convert("RGB")
            W, H = image.size
            boxes = [line.split() for line in
                     (DATASET / "labels" / split / (path.stem + ".txt")).read_text().splitlines()]
            names = [CLASSES[int(b[0])] for b in boxes]
            base = {"split": split, "image": f"dataset/images/{split}/{path.name}"}
            yield path.stem, image, {**base, "kind": "photo", "box": "",
                                     "label": "cavity" if "cavity" in names else "normal"}
            for n, (box, name) in enumerate(zip(boxes, names)):
                cx, cy, w, h = map(float, box[1:])
                pad = 0.65  # half-size factor: the box plus 15% context on each side
                crop = (max(0, int((cx - w * pad) * W)), max(0, int((cy - h * pad) * H)),
                        min(W, int((cx + w * pad) * W) + 1), min(H, int((cy + h * pad) * H) + 1))
                yield f"{path.stem}#{n}", image.crop(crop), {
                    **base, "kind": "tooth", "label": name, "box": ",".join(map(str, crop))}


def main():
    ids, pictures, metadata = map(list, zip(*chunks()))
    vectors = embed(pictures)
    shutil.rmtree(VECTOR_DB, ignore_errors=True)
    store = client().create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    for s in range(0, len(ids), 1000):
        store.add(ids=ids[s:s + 1000], embeddings=vectors[s:s + 1000], metadatas=metadata[s:s + 1000])
    with open(KB / "chunks.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "kind", "split", "label", "image", "box"])
        writer.writeheader()
        writer.writerows({"id": i, **m} for i, m in zip(ids, metadata))
    print(f"indexed {store.count()} chunks, {len(vectors[0])}-dimension vectors")

    # Retrieval check: label each test tooth by its 10 nearest training teeth.
    test = [(v, m["label"]) for v, m in zip(vectors, metadata)
            if m["split"] == "test" and m["kind"] == "tooth"]
    found = store.query(query_embeddings=[v for v, _ in test], n_results=10,
                        where={"$and": [{"split": "train"}, {"kind": "tooth"}]})
    tally = collections.Counter()
    for (_, truth), near in zip(test, found["metadatas"]):
        guess = collections.Counter(m["label"] for m in near).most_common(1)[0][0]
        tally[(truth, guess)] += 1
    total = sum(tally.values())
    right = tally[("cavity", "cavity")] + tally[("normal", "normal")]
    cavities = tally[("cavity", "cavity")] + tally[("cavity", "normal")]
    normals = total - cavities
    print(f"RETRIEVAL accuracy {right / total:.2f} on {total} test teeth "
          f"(always guessing the commoner label: {max(cavities, normals) / total:.2f}); "
          f"cavity recall {tally[('cavity', 'cavity')] / max(cavities, 1):.2f}")


if __name__ == "__main__":
    main()
