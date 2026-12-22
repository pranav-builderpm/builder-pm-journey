"""Draw labelled samples and check the cavity dataset splits.

Usage: python dental/explore_data.py "<path to Cavity Dataset>" [output folder]
"""
import collections
import pathlib
import sys

from PIL import Image, ImageDraw

SPLITS = ("train", "valid", "test")
COLOURS = {"cavity": (255, 40, 40), "normal": (40, 220, 90)}


def read_boxes(label_file):
    """Return [(four corner points, class name)] from a labelTxt file."""
    boxes = []
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 9:
            xy = [float(v) for v in parts[:8]]
            boxes.append((list(zip(xy[0::2], xy[1::2])), parts[8]))
    return boxes


def dhash(image):
    """64-bit difference hash: similar pictures give similar bits."""
    px = list(image.convert("L").resize((9, 8)).getdata())
    return sum(1 << i for i, (r, c) in enumerate((r, c) for r in range(8) for c in range(8))
               if px[r * 9 + c] > px[r * 9 + c + 1])


def draw(image_file, label_file, width=420, height=300):
    image = Image.open(image_file).convert("RGB")
    scale = min(width / image.width, height / image.height)
    image = image.resize((round(image.width * scale), round(image.height * scale)))
    pen = ImageDraw.Draw(image)
    for points, name in read_boxes(label_file):
        pen.polygon([(x * scale, y * scale) for x, y in points], outline=COLOURS[name], width=2)
    tile = Image.new("RGB", (width, height + 20), "white")
    tile.paste(image, ((width - image.width) // 2, 20))
    ImageDraw.Draw(tile).text((4, 4), f"{image_file.parts[-3]}: {image_file.name[:45]}", fill="black")
    return tile


def main(data_dir, out_dir="dental_output"):
    data, out = pathlib.Path(data_dir), pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for split in SPLITS:
        for image_file in sorted((data / split / "images").glob("*.jpg")):
            label_file = data / split / "labelTxt" / (image_file.stem + ".txt")
            items.append((split, image_file, label_file, dhash(Image.open(image_file))))
    if not items:
        sys.exit(f"No images found under {data}")

    # Samples: spread across the three splits and across healthy/unhealthy names.
    groups = collections.defaultdict(list)
    for split, image_file, label_file, _ in items:
        groups[(split, image_file.name.startswith("healthy"))].append((image_file, label_file))
    tiles = []
    for key in sorted(groups):
        group = groups[key]
        step = max(1, len(group) // 2)
        tiles += [draw(*pair) for pair in group[::step][:2]]
    sheet = Image.new("RGB", (420 * 3, 320 * ((len(tiles) + 2) // 3)), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (420 * (i % 3), 320 * (i // 3)))
    sheet.save(out / "samples.jpg", quality=92)

    near = [(a, b) for i, a in enumerate(items) for b in items[i + 1:]
            if a[0] != b[0] and bin(a[3] ^ b[3]).count("1") <= 4]
    print(f"{len(items)} images; {len(near)} near-identical pairs across splits")
    for a, b in near:
        print(f"  {a[0]}/{a[1].name}  ~  {b[0]}/{b[1].name}")
    if near:
        pairs = Image.new("RGB", (840, 320 * min(4, len(near))), "white")
        for row, (a, b) in enumerate(near[:4]):
            pairs.paste(draw(a[1], a[2]), (0, 320 * row))
            pairs.paste(draw(b[1], b[2]), (420, 320 * row))
        pairs.save(out / "near_duplicates.jpg", quality=92)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
