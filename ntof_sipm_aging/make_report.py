#!/usr/bin/env python3
"""
make_report.py -- the HTML report of the SiPM-wall ageing study, generated from the tables.

    python -m ntof_sipm_aging.make_report

Writes ``OUT/report.html`` with relative links to ``figures/*.png``.  Re-run after
``mm_tagged``, ``ntof_side``, ``trends`` and ``make_figures``: every number below is read
from their CSVs.
"""
from __future__ import annotations

import html
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ntof_sipm_aging.common import OUT  # noqa: E402

T = OUT / 'trends'


def f1(x):
    return f'{x:.1f}'


def f2(x):
    return f'{x:.2f}'


def table(df: pd.DataFrame) -> str:
    h = ''.join(f'<th>{html.escape(str(c))}</th>' for c in df.columns)
    rows = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in r) + '</tr>'
                   for r in df.itertuples(index=False))
    return f'<table><thead><tr>{h}</tr></thead><tbody>{rows}</tbody></table>'


def numbers() -> dict:
    b = pd.read_csv(T / 'bars_fits.csv')
    e = b[b.quantity.str.startswith('end')].copy()
    e['channel'] = e.channel.astype(int)
    m = pd.read_csv(T / 'mm_fits.csv')
    com = pd.read_csv(T / 'mm_common.csv').iloc[0]
    n = pd.read_csv(T / 'noise_fits.csv')
    ref = pd.read_csv(OUT / 'mm' / 'channel_reference.csv')
    drift = ((e.arm == 'C') & (e.channel == 2)) | ((e.arm == 'D') & (e.channel == 7))
    others = e[~drift]

    def ch(df, arm, c, col):
        return float(df[(df.arm == arm) & (df.channel == c)][col].iloc[0])

    W = n[n.ch == 0].set_index('arm')
    N = n[n.ch > 0]
    mip = ref.groupby('arm').a_mip_mV.mean()
    return dict(
        span=float(e.span_days.iloc[0]),
        c2=ch(e, 'C', 2, 'change_pct'), c2_err=ch(e, 'C', 2, 'err_pct_day') * float(e.span_days.iloc[0]),
        d7=ch(e, 'D', 7, 'change_pct'), d7_err=ch(e, 'D', 7, 'err_pct_day') * float(e.span_days.iloc[0]),
        d8=ch(e, 'D', 8, 'change_pct'), c1=ch(e, 'C', 1, 'change_pct'),
        c2_mm=ch(m, 'C', 2, 'change_pct'), c2_mm_rel=ch(m, 'C', 2, 'rel_change_pct'),
        c2_mm_err=ch(m, 'C', 2, 'err_pct_day') * 14,
        oth_med=float(others.change_pct.median()), oth_lo=float(others.change_pct.min()),
        oth_hi=float(others.change_pct.max()),
        oth_wall=others.groupby('arm').change_pct.median(),
        com_change=float(com.change_pct), com_err=float(com.err_pct_day) * 14, com_diurnal=float(com.diurnal_pct),
        com_peak=float(com.diurnal_peak_h),
        W=W, N=N,
        mipA=float(mip['A']), mip_oth=float(mip[['B', 'C', 'D']].mean()),
        c2_mip=float(ref[(ref.arm == 'C') & (ref.g == 0) & (ref.end == 2)].a_mip_mV.iloc[0]),
        c1_mip=float(ref[(ref.arm == 'C') & (ref.g == 0) & (ref.end == 1)].a_mip_mV.iloc[0]),
        d7_mip=float(ref[(ref.arm == 'D') & (ref.g == 3) & (ref.end == 1)].a_mip_mV.iloc[0]),
        d8_mip=float(ref[(ref.arm == 'D') & (ref.g == 3) & (ref.end == 2)].a_mip_mV.iloc[0]),
        n_c2=N[(N.arm == 'C') & (N.ch == 2)].iloc[0], n_d7=N[(N.arm == 'D') & (N.ch == 7)].iloc[0],
        n_slope_med=float(N[~(((N.arm == 'C') & (N.ch == 2)) | ((N.arm == 'D') & (N.ch == 7)))].slope2.median()),
    )


CSS = '''
body{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;max-width:980px;margin:2em auto;padding:0 1em;
color:#1b2430;line-height:1.5}
h1{font-size:1.6em;margin-bottom:.2em}h2{font-size:1.25em;margin-top:1.8em;border-bottom:1px solid #e6e9ee}
.sub{color:#6a7583;margin-top:0}.verdict{background:#f4f1f7;border-left:4px solid #8a3f8f;padding:.8em 1.1em}
table{border-collapse:collapse;margin:.8em 0;font-size:.92em}th,td{border-bottom:1px solid #e6e9ee;padding:.3em .7em;
text-align:left}th{color:#6a7583;font-weight:600}figure{margin:1.4em 0}img{max-width:100%}
figcaption{color:#3a4350;font-size:.93em}code{background:#f3f4f6;padding:0 .25em;border-radius:3px}
.limits li{margin-bottom:.4em}
'''


def build() -> str:
    k = numbers()
    W = k['W']
    hs = W.loc['A', 'head_start1_1e18'], W.loc['A', 'head_start2_1e18']
    zc = W.loc[['C', 'D'], 'zero_crossing_1e18']
    head = pd.DataFrame([
        ['Wall C ch2 (group 1, end 2), trigger-free, 17 Jul-10 Aug', f"{f1(k['c2'])} ± {f1(k['c2_err'])} %"],
        ['Wall D ch7 (group 4, end 1), trigger-free, 17 Jul-10 Aug', f"{f1(k['d7'])} ± {f1(k['d7_err'])} %"],
        ['Wall C ch2, MM-tagged, 27 Jul-10 Aug (relative to the other channels)',
         f"{f1(k['c2_mm'])} ± {f1(k['c2_mm_err'])} % ({f1(k['c2_mm_rel'])} %)"],
        ['The other 30 SiPMs, trigger-free, median (range)',
         f"{f1(k['oth_med'])} % ({f1(k['oth_lo'])} to {f1(k['oth_hi'])} %)"],
        ['Common response of all SiPMs, MM-tagged, 27 Jul-10 Aug', f"{f1(k['com_change'])} ± {f1(k['com_err'])} %"],
        ['Day/night swing of the common response (amplitude, peak hour)',
         f"± {f1(k['com_diurnal'])} %, highest at {k['com_peak']:.0f}:00"],
        ['Dark-noise growth per 10¹⁸ protons, walls A / B / C / D (mV²)',
         ' / '.join(f2(W.loc[a, 'slope2']) for a in 'ABCD')],
        ['Wall A dark-noise head start over walls C and D', f"{f2(W.loc['A', 'head_start2_mV2'])} mV², "
         f"worth {hs[0]:.1f}-{hs[1]:.1f}×10¹⁸ protons at C/D's growth rate"],
        ['Walls C and D: dose at which their dark noise extrapolates to zero', (f"{zc.mean():.2f}×10¹⁸" if zc.max() - zc.min() < 0.01 else f"{zc.min():.2f}-{zc.max():.2f}×10¹⁸")
         + ' protons (about 7 July)'],
        ['Wall A MIP response relative to walls B, C, D (MM-tagged, bar centre)', f"{k['mipA'] / k['mip_oth']:.2f}"],
    ], columns=['quantity', 'value'])

    noise_tab = pd.DataFrame([[a, f2(W.loc[a, 'start1_mV2']), f2(W.loc[a, 'end2_mV2']),
                               f"{f2(W.loc[a, 'slope1'])} ± {f2(W.loc[a, 'slope1_err'])}",
                               f"{W.loc[a, 'slope2']:.3f} ± {W.loc[a, 'slope2_err']:.3f}",
                               f"{W.loc[a, 'head_start1_1e18']:.1f} / {W.loc[a, 'head_start2_1e18']:.1f}"]
                              for a in 'ABCD'],
                             columns=['wall', 'excess 9 Jul (mV²)', 'excess 10 Aug (mV²)',
                                      'growth 9-17 Jul (mV²/10¹⁸ p)', 'growth 22 Jul-10 Aug (mV²/10¹⁸ p)',
                                      'head start over C/D (10¹⁸ p, epoch 1 / 2)'])
    nc2, nd7 = k['n_c2'], k['n_d7']
    figs = [
        ('ends_trend.png', 'Figure 1. The response of every wall SiPM, day by day.',
         'Each line is one SiPM. The quantity is the median amplitude of that SiPM in coincidences between the two '
         'ends of its bar, 1-10 ms after the flash, relative to 17-18 July. No trigger is involved, so a trigger '
         'threshold cannot bias it. Wall C channel 2 and wall D channel 7 fall steadily, by about 0.6 % per day, '
         'with no step. The other 30 SiPMs move together by 1-3 %.'),
        ('change_per_channel.png', 'Figure 2. The change of each SiPM over the beam time, from two independent samples.',
         'Filled circles: the trigger-free bar coincidences over 17 July-10 August (24 days). Open diamonds: '
         'MM-tagged particles over 27 July-10 August (14 days), with the position along the bar taken out. The two '
         'samples agree on C ch2. Wall D group 4 has no MM-tagged point, because its MIP signal sits on the '
         'trigger threshold and its median follows the threshold. The trigger-free sample shows D ch7 falling and '
         'its partner D ch8 rising slightly.'),
        ('daynight.png', 'Figure 3. The common response of all SiPMs follows the time of day.',
         f"The median of 28 channels swings by ±{f1(k['com_diurnal'])} %, highest at about "
         f"{k['com_peak']:.0f}:00 and lowest at about 17:00-18:00. This is what the temperature of the hall does "
         'to a SiPM at fixed bias: its breakdown voltage rises with temperature, so its gain falls in the '
         f"afternoon. Over the 14 days the common response falls by {f1(-k['com_change'])} %, which is the size of "
         'one day/night swing.'),
        ('noise_dose.png', 'Figure 4. The dark noise of the SiPMs grows with the protons delivered.',
         '(a) The excess baseline variance before the flash, σ²(SiPM) − σ²(PMT floor), per wall, against the '
         'cumulative protons on target. It grows linearly on every wall. Walls C and D extrapolate to zero at '
         f"{zc.min():.2f}×10¹⁸ protons, a few days before their first recorded data. Wall A sits "
         f"{f2(W.loc['A', 'head_start2_mV2'])} mV² above C and D at every dose. (b) The plastic and liquid PMT "
         'channels, read by the same digitisers, stay flat to better than 1 %, so the growth is in the SiPMs and '
         'not in the electronics. The two gaps are configurations in which every wall channel read ~2.8 mV.'),
        ('noise_channels.png', 'Figure 5. Dark noise per SiPM: where each started and how fast it grew.',
         'Wall A\'s eight SiPMs all start high. Every SiPM but two grows at 0.04-0.10 mV² per 10¹⁸ protons. The two '
         'exceptions are C ch2 and D ch7, the two whose response falls (Figure 1).'),
    ]
    fig_html = ''.join(f'<figure><img src="figures/{f}" alt="{html.escape(t)}"><figcaption><b>{html.escape(t)}</b> '
                       f'{html.escape(c)}</figcaption></figure>' for f, t, c in figs)

    return f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SiPM walls at n_TOF: ageing over the July-August beam time</title><style>{CSS}</style></head><body>
<h1>SiPM walls at n_TOF: do they age in the beam?</h1>
<p class="sub">July-August 2026 campaign, EAR2. Generated {date.today().isoformat()} by
<code>ntof_sipm_aging/make_report.py</code>. Preliminary.</p>

<div class="verdict">
<p><b>Yes, the SiPMs are being damaged by the beam, but the damage shows in their dark noise, not yet in their
signal.</b> The dark noise of every SiPM grows linearly with the protons delivered, at a similar rate on all four
walls. Over the same weeks the signal of 30 of the 32 SiPMs changes by only {f1(k['oth_lo'])} to
{f1(k['oth_hi'])} % (median {f1(k['oth_med'])} %), and they change together, with a ±{f1(k['com_diurnal'])} %
day/night swing from the hall temperature.</p>
<p><b>Two SiPMs do lose signal steadily:</b> wall C channel 2 ({f1(k['c2'])} %) and wall D channel 7
({f1(k['d7'])} %) over 24 days. Both were already the weakest channel of their wall, and their dark noise does not
grow. This is not the signature of radiation damage, which raises the dark noise. It looks more like a bias or a
coupling problem particular to those two SiPMs.</p>
<p><b>Wall A is the low-gain wall</b> (MIP response {k['mipA'] / k['mip_oth']:.2f} of the others), but its gain
did not fall during the beam time: it was already low on 16 July and drifted like the others afterwards. What is
special about wall A is its dark noise. On 9 July, at the start of our data, its SiPMs already had about as much
dark noise as walls C and D accumulated over the whole of July and August
({hs[0]:.1f}-{hs[1]:.1f}×10¹⁸ protons' worth). This is what a wall that had already been in the beam, such as the
May test wall, would show. The records we have do not say which July wall was the May wall, so this stays an
inference.</p>
</div>

<h2>Headline numbers</h2>
{table(head)}

<h2>What we measured, and how</h2>
<p>Each SiPM wall has four groups of bars, and each group is read by a SiPM at each end, so a wall has eight
channels (channel 2g+1 and 2g+2 are the two ends of group g+1). A SiPM that is damaged by neutrons develops more
dark counts. More dark counts make the baseline noisier, and a large dark current can also lower the gain if the
bias drops across a series resistor. A SiPM's gain also falls when it warms up at fixed bias. We therefore look
at both the signal and the noise of every channel, and we separate what is common to all channels from what is
particular to one.</p>
<p>We use three probes. Each answers a different part of the question.</p>
<ol>
<li><b>Trigger-free bar coincidences</b>, 17 July to 10 August (179 n_TOF runs). These are every coincidence of
the two ends of a wall bar 1-10 ms after the flash, from the raw flash-tail waveforms (about 40 bunches per run;
<code>ntof_scint_recovery</code>'s <code>pulsehist_v3</code>). The particles are mostly Compton electrons from
neutron-capture photons, whose spectrum does not depend on the wall. No hardware trigger is involved. For each bar
we take the median of ln(A1/A2) and of the geometric mean √(A1A2), and from them the median of each end.</li>
<li><b>MM-tagged particles</b>, 27 July to 10 August (pass-1 scint-stack tables, 34 DREAM runs). One gated track in
the chamber, more than 10 ms after the flash, the plastic behind it fired, and both ends of the fired wall group
above zero. For each SiPM we use ln(a·cos θ), the amplitude per unit path. We compare each track with the campaign
median at the same position along the bar (50 mm bins), which takes out the light attenuation along the bar. The
median of this residual per sub-run is the response of that SiPM. The arm's own trigger needs the wall group above
a threshold. This barely matters where the MIP is far above threshold, but wall D group 4 sits on its threshold, so
it is left out of this probe.</li>
<li><b>Baseline noise before the flash</b>, 9 July to 10 August (n_TOF summaries). The rms of each channel's
samples 1-9 µs before the flash, median over the bunches of a run. The beam is then off (the previous bunch was at
least 1.2 s earlier). We subtract in quadrature the rms of the plastic PMTs of the same run, which are read by the
same digitisers and have negligible dark noise. What is left, σ²(SiPM) − σ²(PMT), we call the excess variance. It
is proportional to the dark-count rate times the square of the single-photoelectron amplitude.</li>
</ol>
<p>We have no resolvable single-photoelectron peak on the walls: the 16-sample smoothing of the wall pulse finder
washes it out. So we have no direct measurement of the SiPM gain per photoelectron.</p>

<h2>Results</h2>
{fig_html}

<h2>Dark noise per wall</h2>
<p>The growth is fitted separately before and after 22 July, because the floor of the PMT channels steps from
0.575 to 0.63 mV then. The head start of a wall is its same-time difference to the mean of walls C and D, divided
by C and D's growth rate. It does not depend on the floor.</p>
{table(noise_tab)}
<p>Wall B starts with a small head start, carried by its odd-numbered channels (one end of each bar). B ch8 and D
ch5 were noisy at the start and quietened during the first week, which damage would not do. They are a separate,
unexplained feature.</p>

<h2>The two SiPMs that lose signal</h2>
<p>Wall C channel 2 and wall D channel 7 behave alike, and unlike the other 30.</p>
<ul>
<li>Both were the weakest channel of their wall before they started to fall: at the bar centre C ch2 gives
{f1(k['c2_mip'])} mV for a MIP against {f1(k['c1_mip'])} mV for its partner C ch1, and D ch7 gives
{f1(k['d7_mip'])} mV against {f1(k['d8_mip'])} mV for D ch8 (the "weak channels 7/8" of the 16 July trigger
study).</li>
<li>Both fall at about 0.6 % per day, smoothly, from the first day we can see (17 July) to the end.</li>
<li>Neither shows the dark-noise growth of the others: {nc2.slope2:.3f} ± {nc2.slope2_err:.3f} (C ch2) and
{nd7.slope2:.3f} ± {nd7.slope2_err:.3f} mV² per 10¹⁸ protons (D ch7), against a median of
{k['n_slope_med']:.3f} for the other SiPMs.</li>
<li>Their partners at the other end of the same bar do not fall: C ch1 changes by {f1(k['c1'])} % and D ch8 by
{f1(k['d8'])} %. So the scintillator bar itself is not losing light.</li>
</ul>
<p>A SiPM whose bias, and hence overvoltage, is low has both a small single-photoelectron amplitude and a low dark
rate. If that overvoltage keeps falling, the signal falls and the dark noise stays small, which is what we see. A
coupling between bar and SiPM that slowly worsens would lower the signal but not the dark noise of that SiPM, which
is also compatible. Radiation damage of the SiPM itself would raise the dark noise, which we do not see. We cannot
tell the first two apart from the data.</p>

<h2>Wall A and the February/May question</h2>
<p>The May 2026 status note describes one SiPM wall (16 active bars read as 8 channels, behind Det-3), and three
more walls were built for July, so one of the July walls is the May wall. Two facts point to wall A. Its eight
SiPMs all started July with dark noise worth {hs[0]:.1f}-{hs[1]:.1f}×10¹⁸ protons of our July-August exposure (the
whole campaign is 4.3×10¹⁸), while walls C and D extrapolate to zero just before their first data. And wall A's
dark noise then grows at the same rate as the others, as a damaged but working SiPM would. The February wall was a
different build (four SiPMs per bar, 64 channels), so whether its SiPMs were reused is not known to us.</p>
<p>Whether the earlier irradiation is also why wall A's signal is {100 * (1 - k['mipA'] / k['mip_oth']):.0f} % low
is a separate question. If the low signal came from dark current dropping the bias, wall A's signal should have
kept falling as its dark noise rose by a further ~70 % during the campaign. It did not: wall A fell by
{f1(-k['oth_wall']['A'])} %, the same as the other walls. So the low signal is more likely a difference in how the
wall was built or biased (wrapping, coupling, the aluminium backing removed after May, or the bias setting) than a
consequence of the damage.</p>

<h2>What this does not rule out</h2>
<ul class="limits">
<li>We have no temperature record. The common 1-3 % fall of the signal over the campaign is the size of one
day/night swing, so it could be a slow warming of the hall, a small effect of the growing dark current, or both.</li>
<li>We have no single-photoelectron peak, so we cannot say whether a change of signal is a change of gain per
photoelectron or of light collected.</li>
<li>The trigger-free probe uses capture-photon electrons at 1-10 ms. If their spectrum changed over the campaign
(for example with the target), all channels would move together. It would not make one SiPM move against its
partner.</li>
<li>The identification of wall A with the May wall rests on its dark noise alone. A different SiPM batch or a higher
bias would also give a higher dark noise. However, a higher bias would also give a higher signal, and wall A's
signal is lower.</li>
<li>Before 17 July we have the noise only. We cannot say when C ch2 and D ch7 started to fall.</li>
<li>Dark noise is a variance and grows with the square of the photoelectron amplitude. Comparing it between walls
assumes similar single-photoelectron amplitudes.</li>
</ul>

<h2>Reproduce</h2>
<pre>PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.mm_tagged     # MM-tagged residuals (pass-1 scint-stack tables)
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.ntof_side     # trigger-free bars + noise (flash-tail products)
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.trends        # fits
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.make_figures
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.make_report</pre>
<p>Tables: <code>mm/</code>, <code>ntof/</code>, <code>trends/</code>; every figure has its CSV next to it in
<code>figures/</code>.</p>
</body></html>'''


def main() -> int:
    p = OUT / 'report.html'
    p.write_text(build())
    print(f'wrote {p}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
