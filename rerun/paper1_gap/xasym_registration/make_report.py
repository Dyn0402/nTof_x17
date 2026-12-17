"""make_report.py -- figures/ and report.html of the X asymmetry study, from results/*.json (run one_phase, checks, may_beat, pad_class, copper, shape first)."""
import json
import os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import one_phase as O
import survey as S
L = lambda f: json.load(open(f'results/{f}.json'))
R, M, SH = L('one_phase'), L('may_beat'), L('shape')
os.makedirs('figures', exist_ok=True)
plt.rcParams.update({'font.size': 10}); BL, OR, G = '#257de0', '#f47230', '#52514e'
fig, ax = plt.subplots(2, 3, figsize=(9.6, 5.4), dpi=160, sharex=True, sharey='row', constrained_layout=True)
for k, (n, b) in enumerate((('A', 'det3 June-15'), ('B', 'det2'), ('E', 'det4'))):
    U, W, s, a, J, _ = O.prep(b); r = R[n]['blind']; f = O.ph(r['phase'], U, W) % (2 * np.pi); x = np.linspace(0, 2 * np.pi, 200)
    e = np.linspace(0, 2 * np.pi, 13); i = np.digitize(f, e) - 1; B = np.linalg.lstsq(np.c_[np.ones(len(a)), np.sin(f)], a, rcond=None)[0]
    for q, (y, c, cur, t) in enumerate(((a, BL, B[0] + B[1] * np.sin(x), 'fitted'), (s, OR, r['cos'][0] * np.cos(x), 'predicted shape'))):
        m = [(f[i == j].mean(), y[i == j].mean(), y[i == j].std() / np.sqrt((i == j).sum())) for j in range(12) if (i == j).sum() > 25]
        u, v, w = np.array(m).T; h = ax[q, k]; h.axhline(0, color='#c9c8c0', lw=.8)
        h.plot(np.degrees(x), cur, color=G, lw=1.5, label=t); h.errorbar(np.degrees(u), v, yerr=w, fmt='o', color=c, ms=5.5, lw=1.6, label='data')
        h.spines[['top', 'right']].set_visible(False)
        if k == 0: h.legend(frameon=False, fontsize=8.5, loc='upper left' if q else 'upper right')
    ax[0, k].set_title(f'Chamber {n}', fontsize=11); ax[1, k].set(xticks=[0, 90, 180, 270, 360], xlabel='offset of the strips (phase, degrees)')
ax[0, 0].set_ylabel('asymmetry (right − left)'); ax[1, 0].set_ylabel('sharing (right + left), change')
fig.savefig('figures/one_phase.png'); plt.close(fig)

pm = lambda v, d=3: f'{v[0]:+.{d}f} ± {v[1]:.{d}f}'
rows = ''.join(f"<tr><td>{n}</td><td>{R[n]['n']:,}</td><td>{pm(R[n]['blind']['cos'])}</td><td>{pm(R[n]['blind']['sin'])}</td><td>{pm(R[n]['blind']['psi'],0)}</td><td>{R[n]['blind']['p_null']:.3f}</td>"
               f"<td>{pm(R[n]['strip_pitch_minus_pad_um'],2)}</td><td>{pm(R[n]['rotation_mrad'],2)}</td><td>{R[n]['joint']['dchi2_phase']:.0f} ({R[n]['joint']['npar_phase']})</td><td>{R[n]['joint']['dchi2_quadratics']:.0f} (12)</td></tr>" for n in 'ABECD')
m = M['det3 May|X']; pre = lambda f: f'<pre>{open(f"results/{f}.txt").read()}</pre>'
open('report.html', 'w').write(f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>X asymmetry: strip registration or copper?</title><style>
body{{font:16px/1.55 system-ui,sans-serif;color:#1b2430;margin:0}}main{{max-width:980px;margin:auto;padding:28px 18px 60px}}h1{{font-size:1.6rem}}h2{{font-size:1.2rem;margin-top:32px;border-bottom:1px solid #d9dde3}}
.v{{background:#f5f6f8;border-left:4px solid #257de0;padding:10px 16px}}table{{border-collapse:collapse;font-size:.88rem;display:block;overflow-x:auto}}td,th{{padding:5px 9px;border-bottom:1px solid #d9dde3;text-align:left}}img{{max-width:100%}}pre{{font-size:.75rem;overflow-x:auto;background:#f5f6f8;padding:10px}}figcaption{{color:#52606d;font-size:.9rem}}</style></head><body><main>
<h1>The X asymmetry: resistive-strip registration or copper deposition?</h1>
<div class="v"><p><b>Copper deposition cannot produce the asymmetry.</b> Uneven plating, exaggerated up to 1000 times, changes it by at most 0.003. We measure 0.1 to 0.25.</p>
<p><b>The position of the resistive strips relative to the pads explains chambers A and B, and probably E.</b> The offset of the strips is fitted to the asymmetry alone. It then predicts how the total sharing varies over the board.
On A and B a random offset map does as well in fewer than 1 % of the trials ({100*R['A']['blind']['p_null']:.1f} % and {100*R['B']['blind']['p_null']:.1f} %), and on E in {100*R['E']['blind']['p_null']:.0f} %. Chambers C and D do not test it.</p></div>
<h2>What is measured</h2><p>A near-vertical track puts most of its charge on one X strip. The two neighbors should receive the same charge. On the June boards they do not. The difference (the asymmetry) varies smoothly over the board and has both signs.
The sum of the two neighbors (the sharing) also varies. If the resistive strips are printed with almost the pitch of the pads, their offset from the pad centers changes slowly over the board. The asymmetry must then follow the sine of the offset phase, and the sharing must follow the cosine of the same phase.</p>
<figure><img src="figures/one_phase.png" alt="asymmetry and sharing against the phase"><figcaption>Top: the asymmetry against the phase that was fitted to it. Bottom: the sharing, which was not used in the fit. The line is a cosine with a free amplitude. The sign of the cosine is a convention, and the test is that there is no sine term.</figcaption></figure>
<table><tr><th>chamber</th><th>events</th><th>sharing, cosine</th><th>sharing, sine (expected 0)</th><th>phase error (°)</th><th>random maps as good</th><th>strip − pad pitch (µm)</th><th>rotation (mrad)</th><th>Δχ² one phase (parameters)</th><th>Δχ² two quadratics</th></tr>{rows}</table>
<p>One phase per board describes both maps of A and B better than two independent quadratic surfaces, with fewer parameters. On E the two are equal. On C and D the quadratic surfaces are better. The print is 0.05 to 0.15 % larger than the pad grid on A, B and E.</p>
<p>The asymmetry of chamber B is not a pure sine. It changes sign much faster at 180° than at 0°. At 180° the gap between two strips lies over the pad center, so a small change of the offset sends the charge to the other side. The static model gives the same shape: its second harmonic is +0.03 to +0.13, and chamber B has {SH['B']['B2'][0]:+.3f} ± {SH['B']['B2'][1]:.3f}. We made this comparison after we saw the shape. Chamber A has no second harmonic ({SH['A']['B2'][0]:+.3f} ± {SH['A']['B2'][1]:.3f}), which the model does not explain. The data of A cover only half of the phases.</p>
<h2>The May board</h2><p>The strips of the May print are on 683 µm. The offset therefore repeats every 5.5 mm, and no smooth map is expected. An oscillation at this period is expected instead. We find it in X with amplitude {m['a1']:.3f}, a quarter period away from the sharing, as registration requires (p = {m['p_a1']:.3f}). The Y view shows nothing at this period (p = {M['det3 May|Y']['p_a1']:.2f}).</p>
<h2>Full response simulation</h2><p>We simulated the full response with strips of 486 µm on a pitch of 780 µm, at six offsets. The simulation has no amplitude that is fitted to these data. If the charge that lands on a gap goes to the nearest strip, the simulated asymmetry agrees with chamber B in shape and size (factor 1.04 ± 0.19). Chamber E needs a factor 2.3 ± 0.4. Chamber A has a constant asymmetry of about −0.1 in addition, which a strip offset cannot produce. If the charge stays in the gap, the simulation gives almost no asymmetry.</p>
<figure><img src="figures/strip780.png" alt="simulated and measured asymmetry and sharing against the strip offset"><figcaption>Simulation (lines, with statistical uncertainty) and data (points) against the offset of the strips. The phase of the data was fitted to the asymmetry.</figcaption></figure>
<h2>Copper</h2><p>The pads are 9 µm of foil plated to 30 µm, so their thickness and width can vary with the time in the bath. We solved the electrostatics of the board with uneven copper. An asymmetry needs something that distinguishes left from right at every pad. A pad that is thicker or narrower than its neighbor by the amount that a gradient over 400 mm gives is nearly symmetric.
A direction of the bath would also give one sign over the whole board, while the data have both signs. Finally, the X and Y pads are in the same copper layer, and the Y view has no asymmetry.</p>{pre('copper')}
<h2>Checks</h2><p>The first block repeats the fit per session and without the correction for the Y sharing. The last three lines apply the same phase, without any free phase, to tracks selected with the M3 reference. The events of the two samples partly overlap. The phase error is 17° on one session of A, which is 4 standard deviations from zero.</p>{pre('checks')}
<p>The sharing should also depend on whether the track crosses an X pad or an Y pad, with the same cosine. This holds on B and E. On A the test is not clean, because a sine term of the same size is present.</p>{pre('pad_class')}
<h2>What this does not establish</h2><ul><li>The full size on every chamber. The simulation gives about half of the asymmetry on E, and it does not give the constant part on A. That the charge over a gap goes to the nearest strip is an assumption, which the data prefer.</li>
<li>Chambers C and D. C has a small asymmetry. D has a poorly mounted X readout card and few events.</li><li>The photographs show the gaps over the pad centers at the three places where we can see them. We have no photograph that shows the offset changing over a board.</li>
<li>That the June screen had a pitch of 780 µm is our reading of the photographs (780 ± 3 µm). Stephan has not confirmed it.</li><li>The controls on May and det1 use boards of another print, so they exclude a common artifact of the method, not every other cause.</li></ul></main></body></html>''')
