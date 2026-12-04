#!/usr/bin/env python3
"""Build the γ-flash site note (one self-contained HTML file) from note.src.html.

Every <img data-fig="<sub-study>/<name>.png"> in the source names a figure under
$WORK_DATA/nTof_x17/gamma_flash/out/. Each figure is converted once to WebP and stored as a
data URI in a JS table, so a figure shown on several tabs costs nothing extra and the page
needs no network.

    .venv/bin/python ntof_gamma_flash/site_note/build_note.py [--out FILE]
    python3 ~/PycharmProjects/dylan-cern-site/scripts/add-note.py FILE --slug ntof-gamma-flash --force --deploy
"""
import argparse
import base64
import io
import json
import os
import re
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("WORK_DATA", "/media/ucla/work"))
FIGDIR = WORK / "nTof_x17/gamma_flash/out"
MAX_W = 1600


def webp_uri(path: Path) -> str:
    im = Image.open(path)
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGBA")
    if im.width > MAX_W:
        im = im.resize((MAX_W, round(im.height * MAX_W / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=84, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "nTof_x17/gamma_flash/site_note/ntof-gamma-flash.html"))
    args = ap.parse_args()

    src = (HERE / "note.src.html").read_text()
    keys = sorted(set(re.findall(r'data-fig="([^"]+)"', src)))
    missing = [k for k in keys if not (FIGDIR / k).exists()]
    if missing:
        raise SystemExit(f"missing figures: {missing}")
    figs = {k: webp_uri(FIGDIR / k) for k in keys}
    table = "<script>const FIGS=" + json.dumps(figs, separators=(",", ":")) + ";</script>"
    if "<!--FIGS-->" not in src:
        raise SystemExit("note.src.html has no <!--FIGS--> marker")
    html = src.replace("<!--FIGS-->", table)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"{out}  {len(keys)} figures  {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
