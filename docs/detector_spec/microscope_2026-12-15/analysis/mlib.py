"""Shared helpers for the microscope-photo measurements (Saclay photos, 2026-12-15).

Image access, the microscope's own calibration (TIFF tags), and two measurements:
  lattice()  the period and direction of a periodic pattern (pads, strips, mesh) from the 2D Fourier transform,
             refined by maximising the continuous DFT amplitude around the peak.
  profile()  the intensity profile across straight strips after rotating them to vertical.
"""
import datetime
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage, optimize

# The photos and the tables live on the work disk ($WORK_DATA/x17_construction since 2026-12-16), not in the repo.
ROOT = Path(os.environ.get("X17_CONSTRUCTION",
                           os.path.join(os.environ.get("WORK_DATA", "/media/ucla/work"),
                                        "x17_construction", "microscope_2026-12-15")))
SRC = ROOT / "image mx17 mitu 1226"
OUT = ROOT / "analysis"


def all_files():
    """Every photo, oldest first (file modification time = when the microscope saved it)."""
    return sorted(SRC.rglob("*.tif"), key=os.path.getmtime)


def load(rel):
    """Return (image as float array, pixel size in um, metadata dict)."""
    f = SRC / rel if not isinstance(rel, int) else all_files()[rel]
    im = Image.open(f)
    t = im.tag_v2
    meta = dict(file=str(f.relative_to(SRC)), x_mm=t.get(42001), y_mm=t.get(42002), z_mm=t.get(42003),
                px_um=t.get(42012) * 1000, py_um=t.get(42013) * 1000,
                taken=datetime.datetime.fromtimestamp(os.path.getmtime(f)))
    return np.asarray(im.convert("L"), dtype=float), meta["px_um"], meta


def _dft_amp(img, k):
    """|sum I exp(-2 pi i k.r)| for one wave vector k (cycles per pixel), image mean removed."""
    h, w = img.shape
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    ph = np.exp(-2j * np.pi * k[0] * x) * np.exp(-2j * np.pi * k[1] * y)
    return np.abs((img * ph).sum())


def fft_peaks(img, kmin=1 / 400, kmax=1 / 6, n=6):
    """Strongest peaks of the windowed power spectrum, half plane, as (kx, ky, power)."""
    h, w = img.shape
    a = (img - img.mean()) * np.outer(np.hanning(h), np.hanning(w))
    P = np.abs(np.fft.fftshift(np.fft.fft2(a, s=(2 * h, 2 * w)))) ** 2
    ky = np.fft.fftshift(np.fft.fftfreq(2 * h))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(2 * w))[None, :]
    kr = np.hypot(kx, ky)
    P = np.where((kr > kmin) & (kr < kmax) & ((ky > 0) | ((ky == 0) & (kx > 0))), P, 0)
    mx = ndimage.maximum_filter(P, size=5)
    iy, ix = np.nonzero((P == mx) & (P > 0))
    order = np.argsort(P[iy, ix])[::-1][:n]
    return [(kx[0, ix[i]], ky[iy[i], 0], P[iy[i], ix[i]]) for i in order]


def refine(img, k0):
    """Refine a wave vector by maximising the continuous DFT amplitude (Hann-windowed image)."""
    h, w = img.shape
    a = (img - img.mean()) * np.outer(np.hanning(h), np.hanning(w))
    r = optimize.minimize(lambda k: -_dft_amp(a, k), np.asarray(k0), method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-6, maxiter=400))
    return r.x


def period(k, px_um):
    """Period (um) and direction of the wave vector (deg, direction of k = perpendicular to the lines)."""
    kk = np.hypot(*k)
    return px_um / kk, np.degrees(np.arctan2(k[1], k[0]))


def profile(img, angle_deg, crop=0.8):
    """Rotate so that the wave vector at angle_deg points along +x (lines vertical); average the columns.

    Returns the mean column profile of the central crop and the rotated crop itself.
    """
    a = ((angle_deg + 90) % 180) - 90          # wave-vector direction modulo 180
    if abs(a) > 45:                            # strips closer to horizontal: transpose first (x<->y swaps the angle)
        img, a = img.T, 90 - a if a > 0 else -90 - a
        a = ((a + 90) % 180) - 90
    rot = ndimage.rotate(img, a, reshape=False, order=1, mode="nearest")
    h, w = rot.shape
    dy, dx = int(h * (1 - crop) / 2), int(w * (1 - crop) / 2)
    c = rot[dy:h - dy, dx:w - dx]
    return c.mean(axis=0), c


def edges(prof, px_um, smooth_um=6.0, frac=0.25):
    """Edges of the profile: extrema of the smoothed derivative above frac of the largest.

    Returns positions (pixels, sub-pixel by a parabola) and signs (+1 rising, -1 falling).
    """
    s = ndimage.gaussian_filter1d(prof, smooth_um / px_um)
    d = np.gradient(s)
    thr = frac * np.abs(d).max()
    out = []
    for i in range(1, len(d) - 1):
        if abs(d[i]) >= thr and abs(d[i]) >= abs(d[i - 1]) and abs(d[i]) > abs(d[i + 1]):
            y0, y1, y2 = abs(d[i - 1]), abs(d[i]), abs(d[i + 1])
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            out.append((i + off, int(np.sign(d[i]))))
    # keep the strongest of runs of same-sign edges closer than 15 um
    keep = []
    for p, sg in out:
        if keep and keep[-1][1] == sg and p - keep[-1][0] < 15 / px_um:
            if abs(d[int(round(p))]) > abs(d[int(round(keep[-1][0]))]):
                keep[-1] = (p, sg)
        else:
            keep.append((p, sg))
    return keep


def best_angle(img, a0, span=6.0, step=0.1, crop=0.8):
    """Direction of the strip wave vector that maximises the variance of the profile across the strips.

    Straight strips give the sharpest profile when they are exactly vertical after rotation; this is robust where the
    DFT peak is weak (few periods in the field).
    """
    best = None
    for a in np.arange(a0 - span, a0 + span + step / 2, step):
        p, _ = profile(img, a, crop=crop)
        p = ndimage.gaussian_filter1d(p, 2)
        v = np.var(np.gradient(p))
        if best is None or v > best[1]:
            best = (a, v)
    return round(float(best[0]), 2)
