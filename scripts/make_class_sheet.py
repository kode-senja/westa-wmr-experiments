"""Contact sheet with up to 3 crops per brand class, to draft the brand -> object-type table."""
from __future__ import annotations

from PIL import Image, ImageDraw

from common import DS_STRETCH, RESULTS, class_names, read_label_boxes

PER_CLASS = 3
TILE = 150


def main():
    names = class_names(DS_STRETCH)
    crops = {i: [] for i in range(len(names))}
    for split in ("valid", "train"):
        for lp in sorted((DS_STRETCH / split / "labels").glob("*.txt")):
            img_path = next((DS_STRETCH / split / "images").glob(lp.stem + ".*"), None)
            if img_path is None:
                continue
            boxes = [b for b in read_label_boxes(lp) if len(crops[b[0]]) < PER_CLASS]
            if not boxes:
                continue
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                w, h = im.size
                for c, x1, y1, x2, y2 in boxes:
                    if len(crops[c]) >= PER_CLASS:
                        continue
                    crop = im.crop((max(0, x1 * w), max(0, y1 * h), min(w, x2 * w), min(h, y2 * h)))
                    crop.thumbnail((TILE, TILE))
                    crops[c].append(crop)
        if all(len(v) >= PER_CLASS for v in crops.values()):
            break

    cols = 6  # classes per row, each class occupies PER_CLASS tiles
    rows = (len(names) + cols - 1) // cols
    cell_w, cell_h = TILE * PER_CLASS, TILE + 22
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(names):
        r, c = divmod(i, cols)
        ox, oy = c * cell_w, r * cell_h
        draw.text((ox + 4, oy + 4), f"{i}: {name}", fill="black")
        for j, crop in enumerate(crops[i]):
            sheet.paste(crop, (ox + j * TILE, oy + 22))
    out = RESULTS / "e2_ensemble" / "class_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
    # also split into 2 halves for easier viewing
    half = (rows + 1) // 2
    for k, (a, b) in enumerate(((0, half), (half, rows))):
        sheet.crop((0, a * cell_h, sheet.width, b * cell_h)).save(out.with_name(f"class_sheet_part{k + 1}.jpg"), quality=85)
    print(out)


if __name__ == "__main__":
    main()
