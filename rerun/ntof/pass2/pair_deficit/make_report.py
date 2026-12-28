#!/usr/bin/env python3
"""make_report.py -- report.html on the same-chamber pair deficit (data/Geant4 = 0.2).  Clock and pair fraction from results/cap.csv (team/data/cap.py);
12B prediction and capture budget from the team's FINDINGS.md (typed in below with their source)."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[3]))
from sept26_prelim_analysis import figstyle as FS  # noqa: E402,F401
B12 = {r.arm: (r.prediction, r.prediction_err, r.data, r.data_err) for r in pd.read_csv(HERE / 'results/b12_prediction.csv').itertuples()}      # b12_sample/predict.py, 1e7 decays
CAP = {'A': ('2.24', '1.43 ± 0.23', '1.5 (1.0–1.7)'), 'C': ('1.91', '1.15 ± 0.18', '1.2 (0.8–1.4)')}      # control/FINDINGS.md table (b)
C1, C2, CG = '#1f7a8c', '#c0562b', '#9aa3ad'


def main():
    T = pd.read_csv(HERE / 'results/cap.csv'); T = T[T.sel == 'all']; T['mid'] = .5 * (T.lo + T.hi); a = T[T.arm == 'A']
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.7)); ax = axs[0]; t = np.linspace(8, 74, 200); r = a[(a.lo >= 40) & (a.lo < 60)]; k = (r.beta * r.R / np.exp(-r.mid / 29.14)).mean()
    ax.plot(a.mid, a.R, 'o', ms=4, color='#1b2430', label='triggers, dead time corrected'); ax.plot(t, k * np.exp(-t / 29.14), color=C1, label='¹²B, lifetime 29.14 ms'); m = a.cap > .02
    ax.plot(a.mid[m], (a.cap * a.R)[m], 's--', ms=4, color=C2, label='remainder (captures)'); ax.axhline(25, color=CG, lw=1, label='cosmic muons, 25 Hz')
    ax.set_yscale('log'); ax.set_ylim(15, 2e4); ax.set_xlabel('time after the flash (ms)'); ax.set_ylabel('trigger rate (Hz)'); ax.legend(frameon=False, fontsize=8)
    ax = axs[1]
    for q, c in (('A', C1), ('C', C2)):
        g = T[T.arm == q]; ax.errorbar(g.mid, g.f, yerr=g.ferr, fmt='o', ms=4, color=c, label=f'data, chamber {q}')
    ax.axhspan(.23, .30, color=CG, alpha=.35, lw=0, label='¹²B prediction, C to A'); ax.axhspan(1.91, 2.24, color='#e8c9b8', alpha=.7, lw=0, label='Geant4 captures, as first compared')
    ax.axvline(25, color=CG, lw=1, ls=':'); ax.set_ylim(0, 2.5); ax.set_xlabel('time after the flash (ms)'); ax.set_ylabel('events with a second track (%)'); ax.legend(frameon=False, fontsize=8, loc='upper right', bbox_to_anchor=(1, .74))
    for ax in axs: ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(HERE / 'figures/clock_pairs.png', dpi=150)
    b = ''.join(f'<tr><td>{q}</td><td>{p:.2f} ± {e:.2f}</td><td>{d:.3g} ± {s:.2g}</td><td>{d / p:.1f} ± {d / p * np.hypot(e / p, s / d):.1f}</td></tr>' for q, (p, e, d, s) in B12.items())
    N = pd.read_csv(HERE / 'results/capture_prediction.csv').set_index(['arm', 'trigger']); v = lambda q, t: '{:.2f} ± {:.2f}'.format(*N.loc[(q, t), ['prediction', 'prediction_err']])
    c = ''.join(f'<tr><td>{q}</td><td>{x}</td><td>{y}</td><td>{v(q, "0.5 / 0.5 MIP")}</td><td>{v(q, "measured edges")}</td><td>{z}</td></tr>' for q, (x, y, z) in CAP.items())
    css = 'body{font-family:system-ui,sans-serif;max-width:58rem;margin:2rem auto;padding:0 1rem;color:#1b2430;line-height:1.5}table{border-collapse:collapse;margin:.6rem 0 1.2rem;font-size:.9rem}th,td{padding:.25rem .6rem;border-bottom:1px solid #e6e9ee;text-align:right}td:first-child,th:first-child{text-align:left}.verdict{background:#eef5f6;border-left:4px solid #1f7a8c;padding:.6rem 1rem}img{max-width:100%}'
    (HERE / 'report.html').write_text(f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Same-chamber pairs: the factor of five</title><style>{css}</style></head><body>
<h1>Why the data have five times fewer same-chamber pairs than Geant4</h1>
<div class="verdict"><p><b>We compared two different sources.</b> The data number was measured from 25 ms after the flash. About 94 % of the triggers at that time come from the beta decay of ¹²B, and not from neutron captures. Our Geant4 library contains only neutron captures.
A ¹²B decay emits one electron, so it rarely gives a second track. The factor of five is therefore explained. A larger ¹²B simulation (10 million decays) now predicts 60 to 70 % of the second tracks that we measure at late times. The rest, 0.13 to 0.16 % of the events, is not explained yet.</p></div>
<p><b>Replaced on 2026-12-26.</b> The ratios of data to prediction on this page are out of date. The unrelated tracks were not subtracted correctly, and most of the extra pairs in chamber A are X-rays. The present values are in <a href="../../holistic/report.html">the wide check of the n_TOF data</a>.</p>
<h2>What was compared</h2>
<p>We take the events with a track in one chamber and count how many have a second, correlated track in the same chamber. The data gave 0.44 % (A) and 0.41 % (C). Geant4 predicted 2.24 % and 1.91 %.</p>
<img src="figures/clock_pairs.png" alt="Trigger rate and second-track fraction against time after the flash">
<p>The left panel shows the trigger rate against the time after the flash. The late triggers follow the decay of ¹²B. The right panel shows the fraction of events with a second track, before the accidentals are subtracted. This fraction falls with time as ¹²B replaces the captures. The dotted line at 25 ms is the start of the sample that was compared.
The points at early times also contain more accidental pairs, so their height alone does not measure the capture pairs.</p>
<h2>Why we think it is ¹²B</h2><ul>
<li><b>The lifetime.</b> An independent fit that is not affected by dead time (<code>lead/tau.py</code>, 222,168 bunches) gives 29.1 ms from 30 ms on and 30.2 ms from 40 ms on. The choice of the fit range and of the constant background changes it by about ±1 ms. The ¹²B lifetime is 29.14 ms.
A power law, which is the shape expected for captures, fits much worse (χ² 3947 against 904, 262 degrees of freedom). The exponential fit is not perfect either.</li>
<li><b>The energy.</b> The fraction of triggers with more than 7.7 MeV in the plastic is 1.21 ± 0.03 % in the late component and 0.10 ± 0.03 % in the capture component. An aluminium capture cannot give more than 7.7 MeV. ¹²B electrons go up to 13.4 MeV.</li>
<li><b>The number of decays.</b> The fast neutrons of the flash make ¹²B on the carbon of the capsule's CFRP. The expected rate is 91 to 122 triggers per pulse, with an error of about 35 %. The data have 88. This calculation did not contain the aluminium plate behind each SiPM wall, which lowers the expected rate by about 17 %, to 75 to 101.</li>
<li><b>The scintillators alone.</b> Without using any track, the late triggers have fewer events with two wall groups than Geant4 (1.47 % against 3.20 ± 0.17 %). Therefore the reconstruction is not the cause.</li></ul>
<h2>The pair fraction of ¹²B</h2>
<table><thead><tr><th>chamber</th><th>predicted (%)</th><th>data, ¹²B part (%)</th><th>data / prediction</th></tr></thead><tbody>{b}</tbody></table>
<p>The prediction uses simulated ¹²B electrons that pass through the pass-2 reconstruction (<code>b12_sample/</code>, 2,123 events with two true tracks in each chamber). The simulation contains the aluminium plate behind the SiPM wall, and the events are selected with the measured trigger thresholds. The second track is almost always a delta ray of the electron. The first prediction, 0.36 and 0.30 %, came from 381 such events and had an error of 0.04 %. The new one agrees with it within the errors, but it is lower and more precise, and the difference to the data is now 4 standard deviations in A and 6 in C.</p>
<p>The rate of fake pairs in the prediction is still taken from the capture sample. We cannot take it from the ¹²B sample, because our simulation puts the electrons on only 400 recorded noise triggers. These triggers give a second track far from the electron in 1.1 % (A) and 0.4 % (C) of the events with one electron, which is more than the missing part. These extra tracks sit at the same few places again and again, because a handful of the 400 triggers already contain a track.</p>
<p>The data do not show this pattern (<code>b12_sample/second_tracks.py</code>). The second tracks after 25 ms are spread over about 1,300 cells of 10 mm, and the five fullest cells hold only 2.8 % (A) and 1.4 % (C) of them. One place in A, near (190, 170) mm, is noisy, but it gives only 109 of 6,861 pairs. Noise at fixed places is therefore not the cause of the difference. The excess is spread over all separations above 12 mm in A and 24 mm in C.</p>
<h2>The captures alone</h2>
<table><thead><tr><th>chamber</th><th>old library (%)</th><th>old library, corrected by hand (%)</th><th>new library, 0.5 MIP trigger (%)</th><th>new library, measured trigger (%)</th><th>data, capture part (%)</th></tr></thead><tbody>{c}</tbody></table>
<p><b>The new library changes this comparison (2026-12-25).</b> With the trigger at 0.5 MIP it agrees with the data and with the correction that we made by hand. The real trigger needs more energy: 0.285 MeV in the wall and 3.2 MeV in the plastic. With these thresholds the prediction falls by half, and the data have 2.4 ± 0.6 times more pairs than predicted. In the old library the threshold had no effect, because Geant4 gave some captures more than the 7.7 MeV that is available. Now two electrons share at most 7.7 MeV and each loses about 1 MeV in the aluminium plate, so few pairs pass 3.2 MeV. <b>Correction of 2026-12-28:</b> this plate was not on the walls in July, so more pairs pass and the factor of 2.4 is too large.</p>
<p>We therefore cannot say that the capture pairs agree. If the thresholds are 15 % lower than we think, the data are 1.7 times the prediction. If they are 15 % higher, 3.5 times. The data value also assumes how often a capture gives a track. If this is left free, the fits give 2 to 4 %. There is no deficit of pairs in the captures. The data are above the prediction, as they are for ¹²B. The new prediction uses 90 pairs from the four chambers together (<code>lead/fold_newlib.py</code>).</p>
<p>The corrections made by hand to the old library were:</p><ul>
<li><b>The aluminium gammas</b> (× 0.77 ± 0.07). Geant4 emits the 7.72 MeV gamma in 66 % of the captures. The evaluated value is 21 to 27 %. In our library 91 % of the triggered e⁺e⁻ pairs come from this gamma.</li>
<li><b>The same cuts on both sides</b> (× 0.84 ± 0.09 in A, × 0.90 ± 0.09 in C).</li>
<li><b>Real against digitised waveforms</b> (× 0.96 ± 0.07 in A, × 0.84 ± 0.06 in C), measured by overlaying real tracks on real tracks.</li></ul>
<p>A new library with the measured aluminium gammas and the aluminium mechanics was finished on 2026-12-24 (5 billion neutrons). Its true pair fraction is 2.78 ± 0.14 %, against 3.74 ± 0.09 % in the first library. The ratio, 0.74 ± 0.04, agrees with the correction of 0.77 ± 0.07 in the list above.</p>
<h2>What was excluded as the cause</h2><p>The trigger (× 1.03 ± 0.04), random triggers, the event biasing (there is none in this library), the selection cuts, the subtraction of accidentals, the dependence on the run, and a loss of close tracks.</p>
<h2>What this does not settle</h2><ul>
<li>The data have about three times as many capture triggers as the corrected Geant4 at 12 to 25 ms, once the aluminium mechanics are in the simulation too (test of 2026-12-24). The mechanics do not add triggers, they remove some: each simulated SiPM wall has a 2 mm aluminium plate in front of the plastic scintillators. <b>Correction of 2026-12-28:</b> this plate was not on the walls in July (<code>docs/SIPM_WALL_ALUMINIUM.md</code>). The simulation must be redone without it, and the factors in this list then change. The events with a track are roughly consistent, data over simulation 1.1 in A and 1.6 in C, with a large uncertainty from the subtraction of ¹²B. The extra triggers therefore have no track in the chambers, and we have no tested explanation for them.</li>
<li>The late data have 1.4 (A) and 1.7 (C) times the second tracks expected from ¹²B. The excess does not come from noise at fixed places. We do not know its cause. Real tracks from other sources, a few more secondary electrons than in Geant4, and accidental pairs that were not fully subtracted are possible, and we have not tested them.</li>
<li>The capture pair fraction is not known to better than a factor of about 2, because the prediction depends strongly on the trigger threshold. The two-track efficiency was tested with tracks of one file of run_145, which are mostly late. It was not tested at 10 to 20 ms, where the captures are.</li></ul>
<h2>Consequence for other analyses</h2><p>53 % of all selected tracks in A and C come later than 25 ms, and 81 % come later than 12 ms. ¹²B already makes about half of the triggers at 15 ms. An analysis that compares late tracks with simulated capture electrons, or converts their time to a neutron energy, must be checked. The list is in <code>AFFECTED.md</code>.</p>
<p>The work of the five agents is in <code>team/</code> (start with <code>BOARD.md</code>), and the independent checks are in <code>lead/</code>.</p></body></html>''')


if __name__ == '__main__':
    main()
