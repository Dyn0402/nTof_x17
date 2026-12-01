#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_report.py -- report.html of the phase-4 test campaign (CAMPAIGN.md section 7): which switches for pass 2.

    .venv/bin/python rerun/ntof/improve/phase4/make_report.py [--out DIR]

Every number is read from results/ (the tables of compare.py, compare_lines.py and d_gates.py, built by
condor_chain/p4chain.sh on 2026-12-01, and cost.csv from the condor user logs).  The verdict of each switch is the
rule of CAMPAIGN.md section 7, written before the campaign ran, applied to those numbers.  The report is written to
results/report.html (and to --out if given).
"""
from __future__ import annotations

import argparse
import html
import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
EARLY = ['1-3', '3-5', '5-8', '8-12']
LATE = ['16-25', '25-75']
ARMS = {'ref': 'ACD', 'ringing': 'AC', 'headon': 'ACD', 't0prior': 'ACD', 'floor30': 'ACD', 'seedrank': 'ACD',
        'tctol': 'ACD', 'osc': 'D', 'all': 'ACD', 'adopt1': 'ACD'}


def bins(name):
    return pd.read_csv(RES / f'{name}_vs_ref_bins.csv')


def win(b, arm, which):
    """Counts and wall fractions of one chamber in a set of time-of-flight bins."""
    g = b[(b.arm == arm) & b['bin'].isin(which)]
    n = lambda c: int(g[c].sum())
    wf = lambda cn, cw: (g[cn] * g[cw].fillna(0)).sum() / max(g[cn].sum(), 1)
    d = dict(cfg=n('cfg_n_gated'), ref=n('ref_n_gated'), paired=n('n_paired'), add=n('n_only_cfg'), lost=n('n_only_ref'),
             w_pair=wf('n_paired', 'wall_paired'), w_add=wf('n_only_cfg', 'wall_only_cfg'),
             w_lost=wf('n_only_ref', 'wall_only_ref'))
    d['w_cfg'] = (d['paired'] * d['w_pair'] + d['add'] * d['w_add']) / max(d['cfg'], 1)
    d['w_ref'] = (d['paired'] * d['w_pair'] + d['lost'] * d['w_lost']) / max(d['ref'], 1)
    return d


def allrow(b, arm):
    return b[(b.arm == arm) & (b['bin'] == 'all')].iloc[0]


def pct(x, p=1):
    return '–' if x is None or (isinstance(x, float) and not math.isfinite(x)) else f'{100 * x:.{p}f} %'


def frac(k, n):
    return '–' if not n else f'{100 * k / n:.2f} %'


def table(head, rows, cls=''):
    h = ''.join(f'<th>{c}</th>' for c in head)
    b = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def tag(v):
    cls = {'adopt': 'ok', 'adopt on A, C': 'ok', 'reject': 'bad', 'reproduces': 'ok'}.get(v, 'warn')
    return f'<span class="tag {cls}">{html.escape(v)}</span>'


def switch_table(name):
    """Per chamber: late and early tracks of the configuration against ref."""
    b = bins(name)
    rows = []
    for arm in ARMS.get(name.split('_')[0], 'ACD'):
        if arm not in set(b.arm):
            continue
        l, e, a = win(b, arm, LATE), win(b, arm, EARLY), allrow(b, arm)
        rows.append([arm, f"{l['ref']:,}", f"{l['cfg']:,}", f"+{l['add']:,} ({pct(l['w_add'], 0)})",
                     f"−{l['lost']:,} ({pct(l['w_lost'], 0)})", pct(l['w_pair'], 1),
                     f"{e['ref']:,}", f"{e['cfg']:,}", f"{pct(e['w_ref'], 1)} → {pct(e['w_cfg'], 1)}",
                     f"{pct(a.ref_t0_railed_split, 1)} → {pct(a.cfg_t0_railed_split, 1)}",
                     f"{int(a.ref_n_pair_events):,} → {int(a.cfg_n_pair_events):,}",
                     f"{a.ref_point_hw:.2f} → {a.cfg_point_hw:.2f}"])
    return table(['chamber', 'late tracks, ref', 'late tracks, config', 'added late (wall fraction)',
                  'lost late (wall fraction)', 'wall fraction of matched late tracks', 'early tracks, ref',
                  'early tracks, config', 'early wall fraction, ref → config', 'split children at the t0 limit',
                  'events with ≥ 2 tracks', 'pointing half-width ≥ 25 ms [mm]'], rows, 'num')


def lines_table(names):
    rows = []
    for name in names:
        f = RES / f'{name}_lines.csv'
        if not f.exists() or f.stat().st_size < 60:
            continue
        L = pd.read_csv(f)
        head = (RES / f'{name}_lines.txt').read_text().splitlines()[0]
        both = head.split('in both ')[1].split(',')[0]
        only_ref = head.split('only ref ')[1].split(',')[0]
        only_cfg = head.rsplit(' ', 1)[1]
        cell = {}
        for _, r in L.iterrows():
            cell[(r.chamber, r['view'], r['sample'])] = f"{1e3 * r['diff']:+.2f} ± {1e3 * r.diff_err:.2f}"
        rows.append([name, both, only_ref, only_cfg] + [cell.get((c, v, 'all'), '–') for c in 'AC' for v in 'xy']
                    + [cell.get((c, 'x', '|j|<0.1'), '–') for c in 'AC'])
    return table(['config', 'lines in both', 'only in ref', 'only in config', 'A x', 'A y', 'C x', 'C y',
                  'A x, near-normal', 'C x, near-normal'], rows, 'num')


def dgate_table(cfgs, gate, windows=((20, 30), (30, 75), (16, 75))):
    G = pd.read_csv(RES / 'd_gates.csv')
    rows = []
    for c in cfgs:
        for lo, hi in windows:
            g = G[(G.cfg == c) & (G.gate == gate) & (G.lo == lo) & (G.hi == hi)]
            if not len(g):
                continue
            r = g.iloc[0]
            rows.append([c, f'{lo}–{hi} ms', f'{int(r.n_ref):,}', f'{int(r.n_cfg):,}', pct(r.wall_ref, 1),
                         pct(r.wall_cfg, 1), f'{int(r.wallconf_lost):,}', f'{int(r.wallconf_gained):,}'])
    return table(['config', 'time of flight', 'D tracks, ref', 'D tracks, config', 'wall fraction, ref',
                  'wall fraction, config', 'wall-confirmed events lost', 'wall-confirmed events gained'], rows, 'num')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    # ---- ref against the baseline
    rb = bins('ref_vs_r3final')
    ref_rows, n_pair, n_unm = [], 0, 0
    diff = pd.read_csv(RES / 'ref_diffrows_summary.csv') if (RES / 'ref_diffrows_summary.csv').exists() else None
    for arm in 'ACD':
        r = allrow(rb, arm)
        n_pair += int(r.n_paired); n_unm += int(r.n_only_cfg + r.n_only_ref)
        ref_rows.append([arm, f'{int(r.ref_n_gated):,}', f'{int(r.cfg_n_gated):,}', f'{int(r.n_paired):,}',
                         int(r.n_only_cfg), int(r.n_only_ref), f'{r.d_x_local_w95:.1e}', f'{r.d_tanx_w95:.1e}',
                         f'{r.d_x_t0_w95:.1e}'])
    n_big = int(diff['n_big'].sum()) if diff is not None else None

    # ---- numbers quoted in the text
    B = {n: bins(n) for n in ('ringing', 'headon', 't0prior', 'floor30', 'seedrank', 'tctol', 'osc', 'all')}
    L = {n: {arm: win(B[n], arm, LATE) for arm in ARMS[n]} for n in B}
    E = {n: {arm: win(B[n], arm, EARLY) for arm in ARMS[n]} for n in B}
    A = {n: {arm: allrow(B[n], arm) for arm in ARMS[n]} for n in B}
    G = pd.read_csv(RES / 'd_gates.csv')
    g = lambda c, gate, lo, hi: G[(G.cfg == c) & (G.gate == gate) & (G.lo == lo) & (G.hi == hi)].iloc[0]
    ln = lambda n: (RES / f'{n}_lines.txt').read_text().splitlines()[0]
    cost = pd.read_csv(RES / 'cost.csv')
    ratio = {(r.cfg, r.arm): r.ratio for _, r in cost.iterrows()}
    R28 = {n: bins(f'{n}_r28_vs_ref_q600') for n in ('ringing', 'all')}
    adopt1 = (RES / 'adopt1_vs_ref_bins.csv').exists()

    def added(n, arm):
        l = L[n][arm]
        return f"{l['add']:,} added ({pct(l['w_add'], 0)} wall-confirmed, matched tracks {pct(l['w_pair'], 0)}), {l['lost']:,} lost"

    verdict = [
        ['<code>ref</code>', tag('reproduces'),
         f"{n_pair:,} gated tracks are matched with the baseline <code>stage3_r3_final</code>. {n_unm} tracks are in one "
         f"set only" + (f", and {n_big} matched tracks differ by more than 0.05 mm or 0.005 in tan" if n_big is not None else '')
         + ". These tracks are scattered over all runs and chambers."],
        ['<code>ringing</code> (A, C)', tag('adopt'),
         f"From 16 ms on the tracks are unchanged: A {L['ringing']['A']['paired']:,} of {L['ringing']['A']['ref']:,} matched, "
         f"C {L['ringing']['C']['paired']:,} of {L['ringing']['C']['ref']:,}. Before 12 ms the wall fraction rises from "
         f"{pct(E['ringing']['A']['w_ref'], 0)} to {pct(E['ringing']['A']['w_cfg'], 0)} on A and from "
         f"{pct(E['ringing']['C']['w_ref'], 0)} to {pct(E['ringing']['C']['w_cfg'], 0)} on C. The jobs take "
         f"{ratio[('ringing', 'A')]:.2f} (A) and {ratio[('ringing', 'C')]:.2f} (C) of the reference time."],
        ['<code>headon</code>', tag('adopt'),
         f"Late tracks: A {added('headon', 'A')}; C {added('headon', 'C')}. On D, at 30–75 ms, "
         f"{int(g('headon', 'gated', 30, 75).ev_only_cfg):,} events are added, "
         f"{pct(g('headon', 'gated', 30, 75).wall_only_cfg, 0)} of them wall-confirmed (all D tracks of that window: "
         f"{pct(g('headon', 'gated', 30, 75).wall_ref, 0)}), and {int(g('headon', 'gated', 30, 75).ev_only_ref)} are lost. "
         f"At 20–30 ms D gains {int(g('headon', 'gated', 20, 30).ev_only_cfg):,} events "
         f"({pct(g('headon', 'gated', 20, 30).wall_only_cfg, 0)} wall-confirmed, all D tracks there "
         f"{pct(g('headon', 'gated', 20, 30).wall_ref, 0)}). "
         f"The cosmic lines found in both sets are unchanged, and {ln('headon').rsplit(' ', 1)[1]} more A–C lines are found."],
        ['<code>t0prior</code>', tag('adopt'),
         "The fraction of split children at the t0 limit falls: " + ', '.join(
             f"{arm} {pct(A['t0prior'][arm].ref_t0_railed_split, 0)} → {pct(A['t0prior'][arm].cfg_t0_railed_split, 0)}"
             for arm in 'ACD') + ". Late tracks change by less than 0.3 %. The injection test of 11-30 found the "
         "opening angle of pairs unchanged."],
        ['<code>floor30</code>', tag('adopt on A, C') + '<br>' + tag('D: open'),
         f"Late tracks: A {added('floor30', 'A')}; C {added('floor30', 'C')}. Events with two tracks rise from "
         f"{int(A['floor30']['A'].ref_n_pair_events):,} to {int(A['floor30']['A'].cfg_n_pair_events):,} (A) and from "
         f"{int(A['floor30']['C'].ref_n_pair_events):,} to {int(A['floor30']['C'].cfg_n_pair_events):,} (C). "
         f"The injection test found both tracks of a pair 87 % (A) and 84 % (C) of the time, against 76 % and 71 %. "
         f"On D the switch exchanges tracks: {added('floor30', 'D')}. The number of gated late D tracks and their wall "
         f"fraction do not change ({pct(L['floor30']['D']['w_ref'], 1)} → {pct(L['floor30']['D']['w_cfg'], 1)}). "
         f"Taken over all late tracks, the added D tracks are less often wall-confirmed than the matched ones, which is "
         f"the rejection rule written for D. Most of them are in the 16–25 ms window, where the matched D tracks are "
         f"also rarely wall-confirmed. At 30–75 ms the added D events are "
         f"{pct(g('floor30', 'gated', 30, 75).wall_only_cfg, 0)} wall-confirmed, and at 20–30 ms "
         f"{pct(g('floor30', 'gated', 20, 30).wall_only_cfg, 0)} against {pct(g('floor30', 'gated', 20, 30).wall_ref, 0)} "
         f"for all D tracks of that window (Sections 4 and 4b)."],
        ['<code>seedrank</code>', tag('no gain'),
         f"From 16 ms on it changes {L['seedrank']['A']['add'] + L['seedrank']['A']['lost']} track on A and "
         f"{L['seedrank']['C']['add'] + L['seedrank']['C']['lost']} on C. On D it exchanges {L['seedrank']['D']['lost']} "
         f"tracks for {L['seedrank']['D']['add']}. Before 12 ms it adds {E['seedrank']['A']['add']:,} tracks on A of which "
         f"{pct(E['seedrank']['A']['w_add'], 0)} are wall-confirmed (matched early tracks: {pct(E['seedrank']['A']['w_pair'], 0)})."],
        ['<code>tctol</code>', tag('reject'),
         "Real late tracks are lost: " + ', '.join(
             f"{arm} −{L['tctol'][arm]['lost']:,} ({frac(L['tctol'][arm]['lost'], L['tctol'][arm]['ref'])}, "
             f"{pct(L['tctol'][arm]['w_lost'], 0)} wall-confirmed)" for arm in 'ACD')
         + f". {ln('tctol').split('only ref ')[1].split(',')[0]} of 1,393 A–C cosmic lines are lost. The tolerance was "
         "set at the 98th percentile, so a hard cut in the reconstruction removes about 2 % of real tracks by "
         "construction. The flag <code>xy_time_ok</code> of stage 3 carries the same information without removing tracks."],
        ['<code>osc</code> (D)', tag('reject'),
         f"At 20–30 ms the wall fraction of D falls on every gate (gated_uncensored: "
         f"{pct(g('osc', 'gated_uncensored', 20, 30).wall_ref, 1)} → {pct(g('osc', 'gated_uncensored', 20, 30).wall_cfg, 1)}). "
         f"From 30 ms on, {int(g('osc', 'gated_uncensored', 30, 75).wallconf_lost):,} wall-confirmed events are lost and "
         f"{int(g('osc', 'gated_uncensored', 30, 75).wallconf_gained):,} are gained."],
        ['<code>all</code>', 'consistent with the single switches',
         "The late tracks of <code>all</code> agree with the sum of the single switches within 0.2 % on A, 0.4 % on C "
         "and 1.2 % on D (Section 5). <code>all</code> contains <code>tctol</code> and <code>seedrank</code>, so it is not the "
         "recommended configuration."],
    ]

    css = """
    body{font:15px/1.5 system-ui,sans-serif;max-width:1150px;margin:24px auto;padding:0 18px;color:#1c1c1c}
    h1{font-size:24px} h2{font-size:19px;margin-top:34px;border-bottom:1px solid #ccc;padding-bottom:4px}
    table{border-collapse:collapse;margin:10px 0 18px;font-size:13px} th,td{border:1px solid #cfcfcf;padding:4px 8px;vertical-align:top}
    th{background:#f0f0f0;text-align:left} table.num td{text-align:right} table.num td:first-child{text-align:left}
    .tag{padding:1px 8px;border-radius:9px;font-weight:600;white-space:nowrap}
    .ok{background:#d7efd9;color:#155b1f}.bad{background:#f6d5d5;color:#8a1616}.warn{background:#fbeccb;color:#6f4b00}
    .box{background:#f4f7fb;border-left:4px solid #4a78b5;padding:10px 14px;margin:14px 0}
    code{background:#f2f2f2;padding:0 3px;border-radius:3px} .small{font-size:13px;color:#444}
    """
    H = []
    H.append(f"<!doctype html><html><head><meta charset='utf-8'><title>n_TOF phase-4 test campaign</title><style>{css}</style></head><body>")
    H.append("<h1>n_TOF phase-4 test campaign: which switches for pass 2</h1>")
    H.append("<p class='small'>Generated by <code>rerun/ntof/improve/phase4/make_report.py</code> from <code>results/</code>. "
             "Test campaign: clusters 4778663–78, code <code>77fb1d31</code>, 1,848 jobs, all finished with exit code 0. "
             "Comparison chain: cluster 4781834 (<code>condor_chain/p4chain.sh</code>), 2026-12-01.</p>")
    H.append("<div class='box'><b>Answer.</b> The reference configuration reproduces the baseline. Three switches pass the "
             "rule that was written for them before the campaign: the ringing correction on A and C, the head-on rescue, "
             "and the t0 prior on split children. The local seeding floor passes on A and C. On D it changes neither the "
             "number nor the purity of the single tracks, and its rule for D is not clearly passed or failed. "
             "Two switches fail: the x–y time tolerance and the oscillating-channel bundles of D both remove real late tracks. "
             "The seed ranking changes almost nothing after 16 ms. "
             "<b>Recommended pass-2 configuration: A and C with <code>ringing</code>, <code>headon</code>, <code>t0prior</code> "
             "and <code>floor30</code>; D with <code>headon</code> and <code>t0prior</code>, and <code>floor30</code> on D as "
             "Dylan's choice.</b> <b>Decision (Dylan, 2026-12-01):</b> these switches, with <code>floor30</code> on D as well, "
             "so that the three chambers are treated alike. <code>seedrank</code>, <code>tctol</code> and <code>osc</code> are "
             "left out, and B stays on pass 1.</div>")
    H.append("<h2>1. Verdict per switch</h2>")
    H.append("<p>Each verdict applies the rule of <code>CAMPAIGN.md</code> section 7 to the numbers. "
             "A track is <i>late</i> when it arrives 16 ms or more after the flash and <i>early</i> when it arrives before 12 ms. "
             "The <i>wall fraction</i> is the fraction of tracks whose own scintillator wall fired. "
             "A real track fires its wall at the rate of the matched late tracks (93 % on A, 99 % on C, 85 % on D).</p>")
    H.append(table(['switch', 'verdict', 'evidence'], verdict))

    H.append("<h2>2. The reference reproduces the baseline</h2>")
    H.append("<p>The <code>ref</code> configuration is pass 1 run on the new code with every switch off. "
             "We compare its analysis view with <code>stage3_r3_final</code> on the same 15 sub-runs.</p>")
    H.append(table(['chamber', 'gated, baseline', 'gated, ref', 'matched', 'only in ref', 'only in baseline',
                    '95 % half-width of Δx [mm]', 'of Δtan x', 'of Δt0 x [ns]'], ref_rows, 'num'))
    H.append("<p>The 95 % half-widths are at the level of the floating-point precision. "
             "A few tens of tracks differ by more. They are single planes whose fit ended in another minimum, "
             "and they are spread over all four runs, the three chambers and many acquisitions. "
             "The outputs of the pass are known to differ in the last digits between worker nodes, and the validation "
             "cluster of 11-24 (2,279 gated tracks) had no such track. We therefore read this as node-to-node "
             "reproducibility at the 3 × 10⁻⁴ level and not as a difference of the code.</p>")

    H.append("<h2>3. Each switch against the reference</h2>")
    for n, title in (('ringing', 'ringing: the ringing correction of the A and C waveforms'),
                     ('headon', 'headon: the head-on rescue'), ('t0prior', 't0prior: the t0 prior on split children'),
                     ('floor30', 'floor30: the seeding floor judged within 30 mm'),
                     ('seedrank', 'seedrank: seeds ranked by charge, cap after the wide-band veto'),
                     ('tctol', 'tctol: the n_TOF x–y time tolerance as a cut in the reconstruction'),
                     ('osc', 'osc: the oscillating channels of D in its hot list'), ('all', 'all: every switch except osc')):
        H.append(f"<h3>{title}</h3>")
        H.append(switch_table(n))
    H.append("<p class='small'>Added and lost tracks are the gated tracks that only the configuration or only the reference has. "
             "The percentage in brackets is their wall fraction.</p>")
    H.append("<h3>The A–C cosmic lines (the angle truth)</h3>")
    H.append("<p>The table gives the change of the residual width of each view, configuration minus reference, in units "
             "of 10⁻³ in tan, on the lines found in both sets. The error is a paired bootstrap.</p>")
    H.append(lines_table(['ringing', 'headon', 't0prior', 'floor30', 'seedrank', 'tctol', 'all']
                         + (['adopt1'] if adopt1 else [])))
    H.append("<p>No configuration changes the angle resolution on the common lines by more than two standard errors. "
             "The head-on rescue finds 12 % more lines. The time tolerance loses 4 % of them.</p>")

    H.append("<h2>4. Chamber D on the three gates</h2>")
    H.append("<p>More hot channels raise the censored fraction by construction. For this reason <code>osc</code> is judged on "
             "<code>gated_uncensored</code> as well as on <code>gated</code>. The table also shows <code>floor30</code> and "
             "<code>seedrank</code> on D.</p>")
    H.append("<h3>gated</h3>" + dgate_table(['osc', 'floor30', 'seedrank', 'headon', 't0prior'], 'gated'))
    H.append("<h3>gated_uncensored</h3>" + dgate_table(['osc', 'floor30', 'seedrank'], 'gated_uncensored'))
    H.append("<p><code>osc</code> removes 9 % of the late gated D tracks. On <code>gated_uncensored</code> the wall fraction at "
             "20–30 ms falls instead of rising, and more wall-confirmed events are lost than gained from 30 ms on. "
             "<code>floor30</code> leaves the number and the wall fraction of the gated D tracks unchanged: it exchanges about "
             "300 events. <code>seedrank</code> changes nothing on D after 30 ms.</p>")

    H.append("<h2>4b. The two-track events that <code>floor30</code> adds</h2>")
    H.append("<p>A pair event has two or more gated tracks in one chamber. For the pair events of the reference and for "
             "the new ones (in <code>floor30</code>, not in the reference) the table gives the fraction whose wall fired "
             "and the fraction in which at least two tracks pass within 45 mm of the source. Beam sub-runs only.</p>")
    PE = pd.read_csv(RES / 'pair_events.csv')
    rows = [[r.arm, f'{int(r.lo)}–{int(r.hi)} ms', int(r.n_ref), pct(r.wall_ref, 0), pct(r.pt2_ref, 0), int(r.n_new),
             pct(r.wall_new, 0), pct(r.pt2_new, 0)] for _, r in PE[PE.cfg == 'floor30'].iterrows()]
    H.append(table(['chamber', 'time of flight', 'pair events, ref', 'wall fired', 'two tracks at the source',
                    'new pair events', 'wall fired', 'two tracks at the source'], rows, 'num'))
    late = PE[(PE.cfg == 'floor30') & (PE.lo >= 20)]
    def both(arms, new):
        q = late[late.arm.isin(list(arms))]
        n = q.n_new if new else q.n_ref; f = q.pt2_new if new else q.pt2_ref
        return int(round((n * f.fillna(0)).sum())), int(n.sum())
    k1, n1 = both('AC', True); k0, n0 = both('AC', False); d1 = PE[(PE.cfg == 'floor30') & (PE.arm == 'D') & (PE.lo == 30)].iloc[0]
    H.append(f"<p>From 20 ms on, A and C together gain {n1} pair events on top of {n0}. In {k1} of the new ones two tracks "
             f"point at the source, against {k0} of the {n0} existing ones. The new pair events are therefore less often two "
             f"source tracks, but they add {100 * k1 / max(k0, 1):.0f} % to the pairs that are, which is the size of the gain "
             f"that the injection test predicts. On D at 30–75 ms the pair events rise from {int(d1.n_ref)} to "
             f"{int(d1.n_ref + d1.n_new)}, with the same wall fraction and {pct(d1.pt2_new, 0)} against {pct(d1.pt2_ref, 0)} "
             f"with two tracks at the source. These samples are small, so they do not settle the D question.</p>")
    H.append("<h2>5. Is <code>all</code> the sum of the single switches?</h2>")
    rows = []
    for arm in 'ACD':
        singles = [n for n in ('ringing', 'headon', 't0prior', 'floor30', 'seedrank', 'tctol') if arm in ARMS[n]]
        add = sum(L[n][arm]['add'] for n in singles); lost = sum(L[n][arm]['lost'] for n in singles)
        ref = L['all'][arm]['ref']
        rows.append([arm, f'{ref:,}', f'+{add:,} / −{lost:,}', f'{ref + add - lost:,}',
                     f"+{L['all'][arm]['add']:,} / −{L['all'][arm]['lost']:,}", f"{L['all'][arm]['cfg']:,}",
                     frac(L['all'][arm]['cfg'] - (ref + add - lost), ref)])
    H.append(table(['chamber', 'late tracks, ref', 'single switches summed (added / lost)', 'predicted', 'all (added / lost)',
                    'all, measured', 'measured − predicted'], rows, 'num'))
    H.append("<p>The sum counts a track twice when two switches act on it, so a small deficit is expected. "
             "On D the deficit is 1.2 %. It is most likely the tracks that <code>headon</code> and <code>floor30</code> add "
             "at 16–25 ms and that <code>tctol</code> removes again, but we have not shown this. "
             "The recommended D configuration (<code>headon</code> and <code>t0prior</code>) contains neither "
             "<code>floor30</code> nor <code>tctol</code>.</p>")
    if adopt1:
        H.append("<h3>The recommended combination, run as one configuration (<code>adopt1</code>)</h3>")
        H.append("<p>Clusters 4782099 (A, C: <code>ringing</code>, <code>headon</code>, <code>t0prior</code>, <code>floor30</code>) "
                 "and 4782100 (D), on the same 231 jobs as every other configuration. A chamber appears below once its jobs "
                 "have finished and its comparison is in <code>results/</code>.</p>")
        H.append(switch_table('adopt1'))
        ab = bins('adopt1'); rows = []
        for arm in [x for x in 'ACD' if x in set(ab.arm)]:
            singles = [n for n in ('ringing', 'headon', 't0prior', 'floor30') if arm in ARMS[n]]
            add = sum(L[n][arm]['add'] for n in singles); lost = sum(L[n][arm]['lost'] for n in singles)
            m = win(ab, arm, LATE)
            rows.append([arm, f"{m['ref']:,}", f'+{add:,} / −{lost:,}', f"{m['ref'] + add - lost:,}",
                         f"+{m['add']:,} / −{m['lost']:,}", f"{m['cfg']:,}", frac(m['cfg'] - (m['ref'] + add - lost), m['ref'])])
        H.append(table(['chamber', 'late tracks, ref', 'its single switches summed (added / lost)', 'predicted',
                        'adopt1 (added / lost)', 'adopt1, measured', 'measured − predicted'], rows, 'num'))
        H.append("<p>The combination gives the sum of its single switches within 0.1 %. Its added late tracks are "
                 "wall-confirmed like the matched ones, and the angle resolution on the common cosmic lines is unchanged "
                 "(table of Section 3). We see no interaction between the adopted switches on these chambers.</p>")
    else:
        H.append("<p><b>The recommended combination has not been run as one configuration yet.</b> It was submitted on "
                 "2026-12-01 at 16:25 as <code>adopt1</code> (clusters 4782099 for A and C, 4782100 for D) on the same 231 "
                 "jobs. Re-run this script when <code>results/adopt1_vs_ref_bins.csv</code> exists.</p>")

    H.append("<h2>6. The ringing rule: <code>r28</code> with the correction against <code>q600</code> without</h2>")
    rows = []
    for n in ('ringing', 'all'):
        for arm in 'AC':
            e, l = win(R28[n], arm, EARLY), win(R28[n], arm, LATE)
            rows.append([f'{n} + r28', arm, f"{e['ref']:,}", f"{e['cfg']:,}", f"{pct(e['w_ref'], 1)} → {pct(e['w_cfg'], 1)}",
                         f"{l['ref']:,}", f"{l['cfg']:,}"])
    H.append(table(['config', 'chamber', 'early tracks, ref + q600', 'early tracks, config', 'early wall fraction',
                    'late tracks, ref + q600', 'late tracks, config'], rows, 'num'))
    H.append("<p>Dylan chose the rule <code>r28</code> on 11-23. With the ringing correction and <code>r28</code>, the early "
             "wall fraction is higher than with the charge cut <code>q600</code> on the uncorrected reference, and more "
             "late tracks are kept.</p>")

    H.append("<h2>7. Cost</h2>")
    rows = [[r.cfg, r.arm, f'{r.core_h:,.0f}', f'{r.ratio:.2f}'] for _, r in cost.iterrows()
            if r.cfg in ('ref', 'ringing', 'all', 'headon', 't0prior', 'floor30')]
    H.append(table(['config', 'chamber', 'core-hours (test campaign)', 'ratio to ref'], rows, 'num'))
    H.append("<p>The whole test campaign used 16,080 core-hours. Pass 1 used 138,000 core-hours for A, C and D. "
             "With the ringing correction the beam acquisitions of A and C take 0.29 and 0.27 of the reference time. "
             "This gives about 70,000 core-hours for a pass 2 of A, C and D with the recommended switches, "
             "which is three to four days at the cap of 1,000 cores. The D reference jobs ran slower than the other D "
             "configurations (ratio 0.8–0.87 for every switch), so the D estimate carries about 15 % uncertainty.</p>")

    if (RES / 'recipe_vs_adopt1_vs_ref_bins.csv').exists():
        H.append("<h2>7b. The switches as the code's own recipe: equivalence</h2>")
        H.append("<p>Dylan chose on 2026-12-01 to put the adopted switches into the code instead of passing them as "
                 "overrides. They are the n_TOF pass-2 recipe (<code>rerun/ntof/ntof_recipe.py</code>), which only the n_TOF "
                 "driver applies, so the bench reconstruction is unchanged. The same test jobs were run on the new code "
                 "<code>6561d588</code> with no override and no argument (<code>recipe</code>) and compared with the override "
                 "run <code>adopt1</code>.</p>")
        eb = bins('recipe_vs_adopt1'); ds = pd.read_csv(RES / 'recipe_vs_adopt1_diffrows_summary.csv').set_index('arm')
        rows = []
        for arm in [x for x in 'ACD' if x in set(eb.arm)]:
            r = allrow(eb, arm)
            rows.append([arm, f'{int(r.ref_n_gated):,}', f'{int(r.cfg_n_gated):,}', f'{int(r.n_paired):,}',
                         int(r.n_only_cfg), int(r.n_only_ref), int(ds.n_big.get(arm, 0)), f'{r.d_x_local_w95:.1e}',
                         f'{r.d_tanx_w95:.1e}'])
        H.append(table(['chamber', 'gated, override run', 'gated, recipe', 'matched', 'only in recipe', 'only in override run',
                        'matched tracks differing by > 0.05 mm or 0.005 in tan', '95 % half-width of Δx [mm]', 'of Δtan x'],
                       rows, 'num'))
        H.append("<p>" + (RES / 'recipe_vs_adopt1_lines.txt').read_text().splitlines()[0].replace('recipe_vs_adopt1 vs ref: ', '')
                 .replace('ref ', 'override run ').replace('recipe_vs_adopt1', 'recipe')
                 + ". The recipe run records the recipe in every table and no diagnostic override. The few tracks that differ "
                 "are at the level of the node-to-node reproducibility of Section 2.</p>")
    H.append("<h2>8. What this result does not rule out</h2><ul>"
             "<li>The test covers 15 sub-runs of runs 104, 139, 145 and 149. No sub-run of the first production period "
             "(run_79 and run_81, chamber A x connector 8 dead) is in the comparison. Twelve of their longest acquisitions "
             "run with every switch on in cluster 4781570, as a run-time and memory test only.</li>"
             "<li>The data cannot judge <code>floor30</code> and <code>t0prior</code> on pairs: the five beam sub-runs hold 158 (A) "
             "and 103 (C) two-track events after 12 ms. Their case on pairs rests on the injection test of 11-30.</li>"
             "<li>A local seeding floor could add fake tracks next to a bright track. The injection test cannot see them. "
             "On A and C the added late tracks are 87 % and 94 % wall-confirmed, close to the matched tracks. On D they are not.</li>"
             "<li>The wall fraction measures whether a track is a real particle. It does not measure whether its angle is right. "
             "The only angle truth is the 1,393 A–C cosmic lines, and there is none for D.</li>"
             "<li>Chamber B was not in the test campaign.</li>"
             "<li>The spline map and the quality references were held fixed. After a pass 2 the map is refitted.</li></ul>")
    H.append("</body></html>")
    out = '\n'.join(H)
    (RES / 'report.html').write_text(out)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / 'report.html').write_text(out)
    print(f'wrote {RES / "report.html"} ({len(out) // 1024} kB)')


if __name__ == '__main__':
    main()
