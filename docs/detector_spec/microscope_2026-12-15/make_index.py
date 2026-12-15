"""Index the Saclay microscope photos of the MX17 boards (USB stick from Stephan, 2026-12-15).

Reads every TIF under <root>/image mx17 mitu 1226/, writes
  <root>/metadata.csv   stage X/Y/Z (mm) and pixel size (um) from the microscope's private TIFF tags
  <root>/previews/*.png  contrast-stretched copy with a scale bar
  <root>/index.html      contact sheet grouped by folder
Usage: python make_index.py [root]   (default $X17_CONSTRUCTION or the laptop data disk)
"""
import csv, html, os, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
    "X17_CONSTRUCTION", "/media/dylan/data/x17/mx17_construction/microscope_2026-12-15"))
SRC = ROOT / "image mx17 mitu 1226"
# Private tags written by the measuring microscope. 42001-42003: stage X, Y, Z in mm.
# 42012/42013: pixel size in mm (three objectives: 3.95, 1.97, 0.66 um). 42021-42023: illumination settings.
TAG = {"x_mm": 42001, "y_mm": 42002, "z_mm": 42003, "px_mm": 42012, "py_mm": 42013,
       "light_a": 42021, "light_b": 42022, "light_c": 42023}


def scale_bar(im, px_um):
    w, h = im.size
    for L in (1000, 500, 200, 100, 50, 20, 10):
        if L / px_um < 0.3 * w:
            break
    n = int(round(L / px_um))
    d = ImageDraw.Draw(im)
    x0, y0 = w - n - 15, h - 22
    d.rectangle([x0 - 4, y0 - 14, x0 + n + 4, y0 + 10], fill=0)
    d.rectangle([x0, y0, x0 + n, y0 + 5], fill=255)
    d.text((x0, y0 - 13), f"{L} um", fill=255)
    return im


def main():
    prev = ROOT / "previews"
    prev.mkdir(exist_ok=True)
    rows = []
    for f in sorted(SRC.rglob("*.tif")):
        rel = f.relative_to(SRC)
        im = Image.open(f)
        t = im.tag_v2
        r = {"file": str(rel), "folder": str(rel.parent), "w": im.size[0], "h": im.size[1]}
        for k, v in TAG.items():
            r[k] = t.get(v)
        r["px_um"] = round(r["px_mm"] * 1000, 3)
        r["fov_mm"] = f"{im.size[0] * r['px_mm']:.2f} x {im.size[1] * r['px_mm']:.2f}"
        png = str(rel.with_suffix(".png")).replace("/", "__").replace(" ", "_")
        r["preview"] = f"previews/{png}"
        scale_bar(ImageOps.autocontrast(im.convert("L"), cutoff=0.5), r["px_um"]).save(prev / png)
        rows.append(r)
    with open(ROOT / "metadata.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    out = ["<!doctype html><meta charset=utf-8><title>MX17 microscope photos 2026-12-15</title>",
           "<style>body{font:14px sans-serif;margin:20px}figure{display:inline-block;width:330px;margin:6px;"
           "vertical-align:top}img{width:320px}figcaption{font-size:12px}h2{border-bottom:1px solid #ccc}</style>",
           f"<h1>MX17 board microscope photos (Saclay, copied 2026-12-15)</h1><p>{len(rows)} images. "
           "Scale bar from the microscope's own pixel size. Stage X/Y/Z in mm (Z = focus height). "
           "Originals in <code>image mx17 mitu 1226/</code>, tags in <code>metadata.csv</code>.</p>"]
    for folder in dict.fromkeys(r["folder"] for r in rows):
        out.append(f"<h2>{html.escape(folder)}</h2>")
        for r in (r for r in rows if r["folder"] == folder):
            src = html.escape(str(Path("image mx17 mitu 1226") / r["file"]))
            out.append(f"<figure><a href='{src}'><img src='{html.escape(r['preview'])}'></a><figcaption>"
                       f"<b>{html.escape(Path(r['file']).name)}</b><br>{r['px_um']} um/px, FOV {r['fov_mm']} mm<br>"
                       f"X {r['x_mm']:.3f} Y {r['y_mm']:.3f} Z {r['z_mm']:.4f} mm</figcaption></figure>")
    (ROOT / "index.html").write_text("\n".join(out))
    print(f"{len(rows)} images -> {ROOT}/index.html")


if __name__ == "__main__":
    main()
