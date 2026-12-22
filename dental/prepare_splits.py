"""Re-split the data so near-identical photos stay together, in YOLO format.

Usage: python dental/prepare_splits.py "<path to Cavity Dataset>"
"""
import collections
import csv
import random
import shutil
import sys

from PIL import Image

from explore_data import SPLITS, dhash, read_boxes
from paths import CLASSES, DATASET, KB

TARGET = {"train": 0.70, "valid": 0.15, "test": 0.15}
MAX_BITS = 6  # hashes this close are treated as the same photo


def main(source):
    import pathlib
    items = []
    for split in SPLITS:
        for image in sorted((pathlib.Path(source) / split / "images").glob("*.jpg")):
            label = image.parent.parent / "labelTxt" / (image.stem + ".txt")
            items.append((split, image, read_boxes(label), dhash(Image.open(image))))
    if not items:
        sys.exit(f"No images found under {source}")

    parent = list(range(len(items)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if bin(items[i][3] ^ items[j][3]).count("1") <= MAX_BITS:
                parent[root(j)] = root(i)
    groups = collections.defaultdict(list)
    for i, item in enumerate(items):
        groups[root(i)].append(item)

    # Stratify groups by (has a cavity box, is a "healthy" photo).
    strata = collections.defaultdict(list)
    for group in groups.values():
        has_cavity = any(name == "cavity" for g in group for _, name in g[2])
        healthy = group[0][1].name.startswith("healthy")
        strata[(has_cavity, healthy)].append(group)
    rng, assigned = random.Random(0), []
    for key in sorted(strata):
        bucket = strata[key]
        rng.shuffle(bucket)
        total, count = sum(map(len, bucket)), collections.Counter()
        for gid, group in enumerate(sorted(bucket, key=len, reverse=True)):
            split = max(TARGET, key=lambda s: TARGET[s] * total - count[s])
            count[split] += len(group)
            assigned.append((split, f"{int(key[0])}{int(key[1])}-{gid}", group))

    shutil.rmtree(DATASET, ignore_errors=True)
    rows, stats = [], collections.defaultdict(collections.Counter)
    for split, group_id, group in assigned:
        for old_split, image, boxes, _ in group:
            for sub in ("images", "labels"):
                (DATASET / sub / split).mkdir(parents=True, exist_ok=True)
            shutil.copy(image, DATASET / "images" / split / image.name)
            width, height = Image.open(image).size
            lines = []
            for points, name in boxes:
                xs = [min(max(x, 0), width) for x, _ in points]
                ys = [min(max(y, 0), height) for _, y in points]
                w, h = max(xs) - min(xs), max(ys) - min(ys)
                if w > 0 and h > 0:
                    lines.append(f"{CLASSES.index(name)} {(min(xs) + w / 2) / width:.6f} "
                                 f"{(min(ys) + h / 2) / height:.6f} {w / width:.6f} {h / height:.6f}")
                    stats[split][name] += 1
            (DATASET / "labels" / split / (image.stem + ".txt")).write_text("\n".join(lines))
            stats[split]["images"] += 1
            rows.append((image.name, split, old_split, group_id))
    (DATASET / "data.yaml").write_text(
        f"path: {DATASET.resolve()}\ntrain: images/train\nval: images/valid\n"
        f"test: images/test\nnames: {CLASSES}\n")
    with open(KB / "manifest.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "split", "original_split", "photo_group"])
        writer.writerows(sorted(rows))
    print(f"{len(items)} images in {len(groups)} photo groups")
    for split in TARGET:
        print(split, dict(stats[split]))


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) == 2 else sys.exit(__doc__)
