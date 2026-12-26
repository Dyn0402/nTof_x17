#!/usr/bin/env python3
"""Build the EAR2 room viewer: parts/*.json + edits.json -> out/ear2_room.html (one self-contained file).

    ../.venv/bin/python build.py [--no-photos] [--photos DIR] [--out FILE]

Also writes out/parts_all.json, the merged part table with volume and mass (the input for a Geant4 geometry), and stops
if a part breaks the format of SCHEMA.md.
"""
import argparse, base64, datetime, gzip, io, json, math
from pathlib import Path
from materials import MAT
H = Path(__file__).resolve().parent
THREE = Path.home() / "PycharmProjects/dylan-cern-site/js/vendor/three"
GROUPS = [  # key, label, colour, shown at start
    ["beamline", "Beam pipe, collimator, dump", "#7a5cc4", True], ["shielding_floor", "Shielding pile on the floor", "#1b8a5a", True],
    ["shielding_wall", "Other shielding", "#4fa37f", True], ["detector", "Detectors and capsule", "#3d7fd0", True],
    ["structure", "Frames and columns", "#98a3ad", True], ["readout", "Electronics and racks", "#e39a1c", True],
    ["services", "Gas, vacuum, cables, trays", "#c06b8a", True], ["furniture", "Tables, trays, loose items", "#b98d56", True],
    ["room", "Hall: walls, floor, roof", "#cfc6b4", True],
    ["building", "Ground, tunnel, neighbouring lab", "#a58a64", False]]


def volume(p):
    s = p["shape"]
    if s == "box": return math.prod(p["size"])
    if s == "cyl": return math.pi * p["r"]**2 * p["h"]
    if s == "tube": return math.pi * (p["r_out"]**2 - p["r_in"]**2) * p["h"]
    if s == "cone":
        f = lambda a, b: math.pi * p["h"] / 3 * (a * a + a * b + b * b)
        return f(p["r1"], p["r2"]) - f(p.get("r1_in", 0), p.get("r2_in", 0))
    a = lambda q: abs(sum(x0 * z1 - x1 * z0 for (x0, z0), (x1, z1) in zip(q, q[1:] + q[:1]))) / 2
    return (a(p["poly"]) - sum(a(h) for h in p.get("holes", []))) * p["h"]


def load():
    cfg = json.loads((H / "edits.json").read_text())
    parts, seen = [], {}
    for f in cfg["order"]:
        path = H / "parts" / f
        if not path.exists():
            print("missing", f); continue
        for p in json.loads(path.read_text()):
            if p["id"] in cfg["drop"] or any(p["id"].startswith(x) for x in cfg["drop_prefix"]): continue
            assert p["id"] not in seen, f"{p['id']} is in {seen.get(p['id'])} and {f}"
            seen[p["id"]] = f
            for pre, change in cfg["set_prefix"].items():
                if p["id"].startswith(pre): p.update(change)
            p.update(cfg["set"].get(p["id"], {}))
            parts.append(p)
    parts += cfg["add"]
    for k in cfg["set"]: assert k in seen, f"edits.json sets an unknown part {k}"
    for p in parts:
        assert p["group"] in [g[0] for g in GROUPS], (p["id"], p["group"])
        assert p["material"] in MAT, (p["id"], p["material"])
        assert p.get("confidence") in ("measured", "drawing", "fluka", "photo", "guess"), (p["id"], p.get("confidence"))
        if p.get("note_add"): p["note"] = (p.get("note", "") + " " + p.pop("note_add")).strip()
        rho = p.get("density") or MAT[p["material"]][1]
        v = volume(p) / 1000
        assert v >= 0, p["id"]
        if p.get("mass_kg") is not None and v > 0:              # a stated mass wins: spread it over the shape
            rho, p["fill"] = p["mass_kg"] * 1000 / v, 1
        p["rho"] = rho
        p["kg"] = None if rho is None else round(v * rho * p.get("fill", 1) / 1000, 4)
    return cfg, parts


def main():
    a = argparse.ArgumentParser(); a.add_argument("--no-photos", action="store_true")
    a.add_argument("--photos", default=str(Path.home() / "x17/ntof_photos/small")); a.add_argument("--out", default=str(H / "out/ear2_room.html"))
    a = a.parse_args()
    cfg, parts = load()
    poses = []
    for f in sorted((H / "parts").glob("poses_*.json")):
        for q in json.loads(f.read_text()):
            n = q["photo"]
            if n in cfg["drop_poses"]: continue
            q["date"] = f"2026-{n[:2]}-{n[2:4]}"
            q["label"] = f"{int(n[2:4])} {'Jul' if n[:2] == '07' else 'Aug'}, {n[5:7]}:{n[7:9]} UTC"
            img = Path(a.photos) / f"{n}.jpg"
            if not a.no_photos and img.exists():
                from PIL import Image
                im = Image.open(img); im.thumbnail((1000, 1000)); b = io.BytesIO(); im.save(b, "JPEG", quality=70)
                q["img"] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
            poses.append(q)
    poses.sort(key=lambda q: q["photo"])
    data = dict(parts=parts, groups=GROUPS, mat=MAT, poses=poses, epochs=cfg["epochs"], floor_y=cfg["floor_y"], capsule=cfg["capsule"],
                center=cfg["center"], built=datetime.date.today().isoformat())
    gz = lambda p: base64.b64encode(gzip.compress(p.read_bytes(), 9)).decode()
    html = (H / "template.html").read_text().replace("%%DATA%%", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    html = html.replace("%%THREE%%", gz(THREE / "three.module.js")).replace("%%ORBIT%%", gz(THREE / "addons/controls/OrbitControls.js"))
    out = Path(a.out); out.parent.mkdir(exist_ok=True); out.write_text(html)
    (H / "out/parts_all.json").write_text(json.dumps(parts, indent=1))
    print(len(parts), "parts,", len(poses), "photo views,", out, round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__": main()
