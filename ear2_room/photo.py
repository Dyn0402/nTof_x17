#!/usr/bin/env python3
"""Measure in the campaign photos and draw the model on them. Pixels are those of the 1800 px copies in small/ and small_extra/.

  photo.py list                                             photos, camera, which have a pose
  photo.py crop 0714_142722875 X0 Y0 X1 Y1 out.jpg          crop from the full-resolution original
  photo.py overlay 0714_142722875 out.jpg [--only a,b] [--skip a,b] [--labels] [--day 2026-07-20] [--box X0 Y0 X1 Y1] [--parts FILE]
  photo.py solve 0717_090016682 pts.json [--save poses.json]   pose from clicked points: [[u,v, x,y,z], ...] (6 or more, not in one plane)
  photo.py ray 0714_142722875 U V y=-640                    where the line of sight meets a plane (x=, y= or z=)
  photo.py tri U:V@PHOTO U:V@PHOTO ...                      a point seen in two or more photos
  photo.py project PHOTO x y z                              mm to pixels

Poses come from parts/poses_*.json plus every --poses FILE (same format). Poses marked "approx" can be off by 50 px. Lens distortion is
ignored: expect up to ~10 px at the corners of the wide lens. The photos stay out of the repo.
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
H = Path(__file__).resolve().parent
PH = Path(os.environ.get("EAR2_PHOTOS", Path.home() / "x17/ntof_photos"))


def original(n):
    k = n.split("_")[1].split(".")[0].split("(")[0]
    return next(iter(glob.glob(f"{PH}/2026-12-26_zip/*{k}*") + glob.glob(f"{PH}/lxplus_docs/eos_zip_extra/*{k}*")))
def small(n): return Image.open(next(p for d in ("small", "small_extra") if (p := PH / d / f"{n}.jpg").exists())).convert("RGB")


def vfov_exif(n):
    e = Image.open(original(n))._getexif() or {}
    f35 = e.get(41989)
    if not f35: return None
    w, h = small(n).size                                    # f35 refers to the diagonal of 36x24
    return 2 * np.degrees(np.arctan(h / 2 / (f35 * np.hypot(w, h) / 43.267)))


def poses(extra=()):
    P = {}
    for f in [*sorted((H / "parts").glob("poses_*.json")), *map(Path, extra)]:
        for q in json.loads(Path(f).read_text()): P[q["photo"]] = q
    return P


class Cam:
    def __init__(s, q, wh):
        s.w, s.h = wh; s.c = np.array(q["cam"], float); f = np.array(q["look_at"], float) - s.c; f /= np.linalg.norm(f)
        r = np.cross(f, q["up"]); r /= np.linalg.norm(r); s.R = np.array([r, -np.cross(r, f), f]); s.f = s.h / 2 / np.tan(np.radians(q["vfov_deg"]) / 2)
    def __call__(s, X):
        q = (np.atleast_2d(X) - s.c) @ s.R.T; z = q[:, 2]
        with np.errstate(all="ignore"): return np.c_[s.w / 2 + s.f * q[:, 0] / z, s.h / 2 + s.f * q[:, 1] / z], z
    def ray(s, u, v): d = np.array([(u - s.w / 2) / s.f, (v - s.h / 2) / s.f, 1]) @ s.R; return d / np.linalg.norm(d)


def euler(r):                                               # three.js 'XYZ'
    a, b, c = np.radians(r); C, S = np.cos, np.sin
    return np.array([[1, 0, 0], [0, C(a), -S(a)], [0, S(a), C(a)]]) @ np.array([[C(b), 0, S(b)], [0, 1, 0], [-S(b), 0, C(b)]]) @ np.array([[C(c), -S(c), 0], [S(c), C(c), 0], [0, 0, 1]])


def lines(p):
    s, o = p["shape"], []
    if s == "path": return [np.array(p["pts"], float) + np.array(p["pos"])]
    if s in ("cyl", "tube", "cone"):
        t = np.linspace(0, 2 * np.pi, 33); h = p["h"] / 2
        lo, hi = {"cyl": lambda: ([p["r"]], [p["r"]]), "tube": lambda: ([p["r_out"], p["r_in"]],) * 2, "cone": lambda: ([p["r1"]], [p["r2"]])}[s]()
        for rr, y in ((lo, -h), (hi, h)): o += [np.c_[r * np.cos(t), 0 * t + y, r * np.sin(t)] for r in rr]
        o += [np.array([[lo[0] * np.cos(a), -h, lo[0] * np.sin(a)], [hi[0] * np.cos(a), h, hi[0] * np.sin(a)]]) for a in t[:-1:8]]
    else:
        if s == "prism": q, y0, y1 = np.array(p["poly"], float), 0, p["h"]
        else: q, y0, y1 = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * np.array(p["size"])[[0, 2]] / 2, -p["size"][1] / 2, p["size"][1] / 2
        q2 = np.r_[q, q[:1]]; o = [np.c_[q2[:, 0], 0 * q2[:, 0] + y, q2[:, 1]] for y in (y0, y1)] + [np.array([[a[0], y0, a[1]], [a[0], y1, a[1]]]) for a in q]
    R = euler(p.get("rot") or [0, 0, 0]); return [l @ R.T + np.array(p["pos"]) for l in o]


GC = dict(beamline="#b79cff", shielding_floor="#3dff9a", detector="#59b0ff", structure="#ffffff", readout="#ffb03a", services="#ff7fd0", furniture="#ffe14d", room="#ff6a5a", building="#ff6a5a")


def overlay(a, P):
    im = small(a.photo); C = Cam(P[a.photo], im.size); k = 1.0; off = (0, 0)
    if a.box: im = crop(a.photo, a.box); k = im.size[0] / (a.box[2] - a.box[0]); off = a.box[:2]
    day = a.day or f"2026-{a.photo[:2]}-{a.photo[2:4]}"; D = ImageDraw.Draw(im)
    for p in json.loads(Path(a.parts).read_text()):
        if not (p.get("date_from") or "0") <= day <= (p.get("date_to") or "9"): continue
        if a.only and not any(p["id"].startswith(x) for x in a.only.split(",")): continue
        if a.skip and any(p["id"].startswith(x) for x in a.skip.split(",")): continue
        if not a.only and p["group"] in ("room", "building"): continue
        first = None
        for l in lines(p):
            m = np.concatenate([np.linspace(x, y, 6) for x, y in zip(l[:-1], l[1:])]); u, z = C(m); u = (u - off) * k
            for i in range(len(u) - 1):
                if z[i] > 60 and z[i + 1] > 60 and abs(u[i:i + 2]).max() < 2e4: D.line([*u[i], *u[i + 1]], fill=GC[p["group"]], width=2)
            if first is None and z[0] > 60: first = u[0]
        if a.labels and first is not None and 0 < first[0] < im.size[0] and 0 < first[1] < im.size[1]: D.text(first, p["id"], fill=GC[p["group"]], stroke_width=2, stroke_fill="black")
    im.save(a.out, quality=88)


def crop(n, b, out=None, m=1500):
    i = ImageOps.exif_transpose(Image.open(original(n))).convert("RGB"); r = i.size[0] / small(n).size[0]; i = i.crop([int(c * r) for c in b]); s = m / max(i.size)
    if s < 1: i = i.resize([int(c * s) for c in i.size])
    
    if out: i.save(out, quality=92)
    return i


def solve(n, pts, f_free=.02):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Ro
    pts = np.array(pts, float); uv, X = pts[:, :2], pts[:, 2:]; w, h = small(n).size; v0 = vfov_exif(n) or 60; f0 = h / 2 / np.tan(np.radians(v0) / 2)
    def proj(v): q = Ro.from_rotvec(v[:3]).apply(X - v[3:6] * 1000); z = np.where(q[:, 2] > 1, q[:, 2], 1); return np.c_[w / 2, h / 2] + v[6] * f0 * q[:, :2] / z[:, None], q[:, 2]
    def res(v): u, z = proj(v); return np.r_[((u - uv) / 4).ravel(), np.minimum(z - 50, 0), (v[6] - 1) / f_free]
    best = None; c = X.mean(0); rng = np.random.default_rng(1)
    for _ in range(150):                                    # random starts: camera around the points, looking at them, roughly upright
        d = rng.normal(size=3); d[1] = abs(d[1]) if rng.random() < .7 else d[1]; C0 = c + d / np.linalg.norm(d) * rng.uniform(400, 2500)
        q = dict(cam=C0, look_at=c, up=[0, 1, .01], vfov_deg=v0); R = Cam(q, (w, h)).R
        s = least_squares(res, np.r_[Ro.from_matrix(R).as_rotvec(), C0 / 1000, 1], loss="soft_l1", max_nfev=60)
        if best is None or s.cost < best.cost: best = s
    s = least_squares(res, best.x, loss="soft_l1"); u, z = proj(s.x); R = Ro.from_rotvec(s.x[:3]).as_matrix(); C = s.x[3:6] * 1000
    e = np.sqrt(np.diag(np.linalg.pinv(s.jac.T @ s.jac)))[3:6] * 1000; d = np.hypot(*(u - uv).T)
    q = dict(photo=n, cam=[round(float(x), 1) for x in C], look_at=[round(float(x), 1) for x in C + R[2] * max(500, float(np.median(z)))], up=[round(float(-x), 4) for x in R[1]],
             vfov_deg=round(float(np.degrees(2 * np.arctan(h / 2 / (f0 * s.x[6])))), 2), quality="solved", rms_px=round(float(np.sqrt((d**2).mean())), 2))
    print(json.dumps(q)); print("focal/EXIF %.3f, camera +- %s mm, residuals px:" % (s.x[6], np.round(e, 1)), np.round(d, 1)); return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("cmd"); ap.add_argument("photo", nargs="?"); ap.add_argument("rest", nargs="*")
    ap.add_argument("--poses", action="append", default=[]); ap.add_argument("--only"); ap.add_argument("--skip"); ap.add_argument("--labels", action="store_true"); ap.add_argument("--day")
    ap.add_argument("--box", nargs=4, type=float); ap.add_argument("--parts", default=str(H / "out/parts_all.json")); ap.add_argument("--save"); a = ap.parse_intermixed_args(); P = poses(a.poses)
    if a.cmd == "list":
        for f in sorted([*(PH / "small").glob("*.jpg"), *(PH / "small_extra").glob("*.jpg")], key=lambda f: f.stem): n = f.stem; q = P.get(n); print(n, small(n).size, f"vfov {vfov_exif(n) or 0:.1f}", (q["quality"], q["cam"]) if q else "")
    elif a.cmd == "crop": crop(a.photo, list(map(float, a.rest[:4])), a.rest[4])
    elif a.cmd == "overlay": a.out = a.rest[0]; overlay(a, P)
    elif a.cmd == "project": print(Cam(P[a.photo], small(a.photo).size)([list(map(float, a.rest[:3]))]))
    elif a.cmd == "ray":
        C = Cam(P[a.photo], small(a.photo).size); d = C.ray(float(a.rest[0]), float(a.rest[1])); ax, v = a.rest[2].split("="); i = "xyz".index(ax); print(np.round(C.c + d * (float(v) - C.c[i]) / d[i], 1))
    elif a.cmd == "tri":
        A, b, L = np.zeros((3, 3)), np.zeros(3), []
        for t in [a.photo, *a.rest]:
            uv, n = t.split("@"); C = Cam(P[n], small(n).size); d = C.ray(*map(float, uv.split(":"))); M = np.eye(3) - np.outer(d, d); A += M; b += M @ C.c; L.append((n, C, uv))
        X = np.linalg.solve(A, b); print("point", np.round(X, 1), " miss px", [round(float(np.hypot(*(C(X)[0][0] - list(map(float, uv.split(":")))))), 1) for n, C, uv in L])
    elif a.cmd == "solve":
        q = solve(a.photo, json.loads(Path(a.rest[0]).read_text()))
        if a.save: f = Path(a.save); L = [r for r in (json.loads(f.read_text()) if f.exists() else []) if r["photo"] != a.photo] + [q]; f.write_text(json.dumps(L, indent=1))
    else: ap.error(a.cmd)


if __name__ == "__main__": main()
