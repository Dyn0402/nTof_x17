"""Our beam (phase-4 FLUKA + optical transport) against the 2021 TimepixQuad fits in EAR2.

Measured: F. Murtas, n_TOF meeting, November 2021, slides 6-9. E > 1 MeV, 28 mm sensor, bivariate Gaussian fits.
The transport is fitted in the same way, inside a 28 mm sensor centred on the beam.
Writes compare.csv, figures/timepix.png and report.html next to this file.  About 1 minute.
    python ear2_beam/timepix2021/compare.py --ps DIR_WITH_EAR2.bin
"""
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ear2_beam import optical_transport as T
from ear2_beam.beam import to_chamber

#: sigma_x, sigma_y (mm), rho, side the image is seen from ('below' = beam into the page), slides 8-9
MEAS = {'L07': (13.9, 13.1, -0.12, 'above'), 'C05': (18.4, 21.6, 0.37, 'below')}
ARROW = np.degrees(np.arctan2(637-128, 1922-1530))      # the 'Proton direction' arrow of slide 9, from its pixels
HALF = 14.08                                            # mm, 512 pixels of 55 um
BANDS = {'>1 MeV': (1e6, 1e12), '1-10 MeV': (1e6, 1e7), '>10 MeV': (1e7, 1e12), '<1 keV': (0, 1e3)}
HS = np.arange(19.25, 21.51, .25)


def ellipse(sx, sy, r):
    w, v = np.linalg.eigh([[sx**2, r*sx*sy], [r*sx*sy, sy**2]])
    return np.sqrt(w[1]), np.sqrt(w[0]), np.degrees(np.arctan2(v[1, 1], v[0, 1])) % 180


def bearing(t, axes):
    """Compass bearing (mod 180) of a direction at angle t from FLUKA x towards FLUKA z."""
    n, e = to_chamber(np.cos(np.radians(t)), np.sin(np.radians(t)), axes)
    return np.degrees(np.arctan2(e, n)) % 180


def fit(x, z, w, mx, mz):
    e = np.linspace(-HALF, HALF, 15); c = .5*(e[1:]+e[:-1])
    h = np.histogram2d(x-mx, z-mz, (e, e), weights=w)[0]
    v = np.histogram2d(x-mx, z-mz, (e, e), weights=w**2)[0]
    X, Z = np.meshgrid(c, c, indexing='ij'); s = np.sqrt(v+np.median(v))
    def f(p):
        A, a, b, sx, sy, r = p
        u, t = (X-a)/sx, (Z-b)/sy
        return ((A*h.max()*np.exp(-(u*u-2*r*u*t+t*t)/(2*(1-r*r)))-h)/s).ravel()
    return least_squares(f, [1, 0, 0, 12, 12, 0], bounds=([0, -14, -14, 3, 3, -.9], [5, 14, 14, 80, 80, .9])).x


def job(a):
    coll, band, L, rep, src = a
    rng = np.random.default_rng([rep, int(L*100), list(BANDS).index(band)])
    T.RMAX = 4.5 if coll == 'july2021' else 7.0
    R = T.transport(src, T.COLLIMATION[coll], L, 150, rng)
    x, z, w = 10*R[:, 0], 10*R[:, 1], R[:, 4]
    mx, mz = np.average(x, weights=w), np.average(z, weights=w)
    M, m, t = ellipse(*fit(x, z, w, mx, mz)[3:])
    return dict(coll=coll, band=band, L=L, rep=rep, cx=mx, cz=mz, major=M, minor=m, axis=t)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ps', required=True); a = ap.parse_args()
    d = T.load(a.ps); E = d['E']*1e9 if d['E'].max() < 1e5 else d['E']
    rng = np.random.default_rng(1); jobs = []
    for b, (lo, hi) in BANDS.items():
        s = d[(E > lo) & (E < hi)]; s = s[rng.permutation(len(s))[:60000]]
        for rep, part in enumerate(np.array_split(s, 3)):           # three independent samples give the error
            jobs += [('july2021', b, L, rep, part) for L in HS]
            if b == '>1 MeV': jobs += [('fission', b, L, rep, part) for L in (20.25, 21.)]
    with Pool(6) as p: r = pd.DataFrame(p.map(job, jobs, chunksize=1))
    r['bearing'] = bearing(r.axis, 'turned'); r['bearing_old'] = bearing(r.axis, 'old')
    g = r.groupby(['coll', 'band', 'L']).agg(['mean', 'std']).drop(columns='rep', level=0)
    g.columns = ['_'.join(c) for c in g.columns]; g = g.reset_index(); g.round(3).to_csv(HERE/'compare.csv', index=False)
    print(g[g.band == '>1 MeV'][['coll', 'L', 'major_mean', 'major_std', 'minor_mean', 'minor_std', 'axis_mean', 'axis_std', 'bearing_mean', 'bearing_old_mean', 'cx_mean', 'cz_mean']].round(1).to_string())
    print('arrow on slide 9: %.0f deg from X' % ARROW)
    for k, (sx, sy, rho, side) in MEAS.items():
        M, m, t = ellipse(sx, sy, rho); print(k, 'major %.1f minor %.1f axis %.0f deg from X, seen from %s' % (M, m, t, side))
        q = g[(g.coll == 'july2021') & (g.band == '>1 MeV')]
        print('   height from the major axis %.2f m, from the minor axis %.2f m' % (np.interp(M, q.major_mean, q.L), np.interp(m, q.minor_mean, q.L)))
        # sensor sides parallel to the walls: compass bearing of image Y = 0, 90, 180, 270
        s = 1 if side == 'above' else -1
        print('   bearing of the long axis if image Y points N/E/S/W:', [round((Y + s*(90-t)) % 180) for Y in (0, 90, 180, 270)])

    # ---- figure and report ----
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    J = g[g.coll == 'july2021']
    for b, c in (('>1 MeV', '#2a78d6'), ('<1 keV', '#9a9a9a')):
        q = J[J.band == b]
        ax[0].errorbar(q.L, q.major_mean, q.major_std, color=c, label=f'{b}, long axis')
        ax[0].errorbar(q.L, q.minor_mean, q.minor_std, color=c, ls='--', label=f'{b}, short axis')
    q = J[J.band == '>1 MeV']; out = {}
    for k, (sx, sy, rho, side) in MEAS.items():
        M, m, t = ellipse(sx, sy, rho); hM, hm = np.interp(M, q.major_mean, q.L), np.interp(m, q.minor_mean, q.L)
        h = .5*(hM+hm); out[k] = (M, m, t, hM, hm)
        ax[0].plot([h, h], [m, M], 'o', color='#d1495b', ms=7, mfc='w' if k == 'L07' else '#d1495b', label=f'Timepix {k}')
    ax[0].set(xlabel='Height above the target centre (m)', ylabel='Gaussian width in a 28 mm sensor (mm)', ylim=(0, 32))
    ax[0].legend(frameon=False, fontsize=9)
    ax[0].set_title('Width (height of the points is fitted)', loc='left', fontsize=10.5)
    a2 = ax[1]; a2.set_aspect('equal'); a2.axis('off'); a2.set(xlim=(-1.35, 1.35), ylim=(-1.35, 1.35))
    def line(b, r, **k): u = np.radians(b); a2.plot([-r*np.sin(u), r*np.sin(u)], [-r*np.cos(u), r*np.cos(u)], **k)
    bn, bo = q.bearing_mean[q.L == 21.].item(), q.bearing_old_mean[q.L == 21.].item(); bm = (0 - (90-out['C05'][2])) % 180
    line(bn, 1, color='#2a78d6', lw=3, label=f'Transport, hall turned 141.84° ({bn:.0f}°)')
    line(bo, 1, color='#9a9a9a', lw=2, label=f'Transport, old axes ({bo:.0f}°)')
    line(bm, 1, color='#d1495b', lw=2, label=f'Timepix C05, image Y = N or S ({bm:.0f}°)')
    line(bm+90, 1, color='#d1495b', lw=1.2, ls=':', label=f'Timepix C05, image Y = E or W ({(bm+90)%180:.0f}°)')
    for s, x, y in (('N', 0, 1.15), ('E', 1.15, 0), ('S', 0, -1.15), ('W', -1.15, 0)): a2.text(x, y, s, ha='center', va='center')
    a2.legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(.5, -.02)); a2.set_title('Long axis of the fast beam, from above', fontsize=10.5)
    (HERE/'figures').mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(HERE/'figures/timepix.png', dpi=150)
    at = lambda b, c: np.interp(21., J[J.band == b].L, J[J.band == b][c])
    rows = ''.join(f'<tr><td>{k}</td><td>{v[0]:.1f}</td><td>{v[1]:.1f}</td><td>{v[3]:.2f}</td><td>{v[4]:.2f}</td></tr>' for k, v in out.items())
    turn = abs((bm-bn+45) % 90-45); old = abs((bm-bo+45) % 90-45)
    (HERE/'report.html').write_text(f'''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>EAR2 beam against Timepix 2021</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:900px;margin:auto;padding:24px 16px;color:#191919;background:#fff}}img{{max-width:100%}}td,th{{text-align:left;padding:5px 16px 5px 0;border-bottom:1px solid #ddd}}</style>
<h1>Our EAR2 beam against the 2021 Timepix images</h1>
<p><b>The shape of the fast beam in our model agrees with this measurement, which we had not used before.</b> The model says that neutrons above 1 MeV form an ellipse, which is stretched along the
proton direction and grows longer with height. Two Timepix sensors in EAR2 saw such an ellipse in 2021.</p>
<h2>What was compared</h2>
<p>F. Murtas showed Gaussian fits of two images above 1 MeV (<a href="https://indico.cern.ch/event/1084557/contributions/4614434/attachments/2353484/4015488/nToF%20November%202021.pdf">November 2021</a>, slides 6 to 9).
We moved the neutrons of the n_TOF FLUKA file through the small collimator and fitted them in the same way, inside a 28 mm sensor.</p>
<img src="figures/timepix.png" alt="Widths against height, and direction of the long axis">
<h2>Widths</h2><table><tr><th>Sensor</th><th>long axis (mm)</th><th>short axis (mm)</th><th>height from long (m)</th><th>height from short (m)</th></tr>{rows}</table>
<p>The slides do not give the heights, so we read them from the model. The long and the short axis ask for the same height to 0.2 m, for both sensors. The upper sensor hangs under the flange of the upper
beam pipe, which starts at 20.92 m in the FLUKA geometry. The model therefore gives the right place for it. The height of the lower sensor is not checked.</p>
<p>Slow neutrons would be nearly round in the model ({at("<1 keV","major_mean"):.0f} by {at("<1 keV","minor_mean"):.0f} mm at 21 m), so the stretching belongs to the fast neutrons.
The big collimator would give a much flatter image ({g[(g.coll=="fission")&(g.L==21.)].major_mean.item():.0f} mm), so it does not fit.</p>
<h2>Direction</h2>
<p>The long axis of the upper image is {turn:.0f}° from our model with the hall turned by 141.84°, and {old:.0f}° from the old axes. This assumes that the sensor was parallel to the walls. We do not know which wall its Y axis
faced, so directions are only compared up to steps of 90°, where the largest possible difference is 45°. This supports the turned axes but does not prove them. The slide also draws the proton direction, at {ARROW:.0f}° from X, close to the long axis.</p>
<h2>What this does not rule out</h2><ul>
<li><b>It does not test the place of the beam centre.</b> The sensors were moved onto the beam, and the survey of their final place is not in the slides.</li>
<li>One labelling in the photo (sensor "top" towards the west wall) would put the arrow 90 to 100° from the proton direction of the maps. The link between this label and the image axes is not given.</li>
<li>The lower image is nearly round. Its long axis is about 30° from the model, and we have no error for it.</li>
<li>The sensor covers 28 mm only, and its efficiency against energy is not included. The ratio of long to short axis at 21 m is {at("1-10 MeV","major_mean")/at("1-10 MeV","minor_mean"):.2f} for 1 to 10 MeV and {at(">10 MeV","major_mean")/at(">10 MeV","minor_mean"):.2f} above 10 MeV; C05 has {out["C05"][0]/out["C05"][1]:.2f}.</li>
<li>The slow beam, which makes the captures in our capsule, is not tested here.</li></ul></html>''')
