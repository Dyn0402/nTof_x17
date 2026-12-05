#!/usr/bin/env python3
"""Build the HTML report of the earlier-tests extension of the gamma-flash study.

The text is README.md of this directory (the synthesis); the report appends the main figures of the five parts with
captions and copies them to <out>/figures/, so the page works from disk, from the DAQ page's Analysis tab (relative
links) or copied elsewhere.

    .venv/bin/python ntof_gamma_flash/earlier_tests/make_report.py [--out DIR]

Default output: $WORK_DATA/nTof_x17/gamma_flash/earlier/report/ (falls back to earlier_tests/report_out/).
"""
from __future__ import annotations

import argparse
import datetime
import html
import os
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash/earlier'

# (part, path relative to WORK, caption)
FIGURES = [
    ('Arrival time', 'strip_feb/fig/deposition_MGAS4.png',
     'February 1 GS/s strip in the 6 mm He/Eth gap (MGAS4): the bunch-to-bunch variance of the pulse and its '
     'deconvolution with the 350 ns drift time. The deposits reach half height 104–129 ns after the onset.'),
    ('Arrival time', 'strip_feb/fig/shape_MGAS4.png',
     'February strip: mean flash pulse of dedicated and parasitic bunches, with the forward model.'),
    ('Arrival time', 'dream_lowhv/out/timeprof_drift_fields.png',
     'February DREAM, 6 mm gap: the unfolded flash current at three drift fields. A factor 4 in drift field widens '
     'it by only 40 ns, so the width is the arrival spread of the particles.'),
    ('Arrival time', 'dream_lowhv/out/timeprof_gaps.png',
     'February DREAM: flash current in the 6, 11 and 30 mm gaps.'),
    ('Targets', 'dream_lowhv/out/excess_current.png',
     'February DREAM: the current that the carbon and B4C targets add over no target. A third to a half arrives '
     'after 1.4 µs, the flight time of 1–2 MeV neutrons.'),
    ('Targets', 'dream_lowhv/out/charge_vs_V.png',
     'February DREAM: flash charge per proton against resist voltage, per target and gap.'),
    ('Targets', 'nov25/out/targets/targets.png',
     'November 2025: flash charge per pulse with each target, relative to no target.'),
    ('Targets', 'hv_current/figures/cmp_tgt_he6_Al.png',
     'February supply current, He/Eth 6 mm, Al frame: carbon, Pb and B4C against the empty holder.'),
    ('Profile', 'dream_lowhv/out/profile_ratios_target.png',
     'February DREAM: target / no-target ratio of the profiles across the chamber. The charge a light target adds '
     'rises with height.'),
    ('Profile', 'dream_lowhv/out/profile_raw.png',
     'February DREAM: raw flash profiles along the two views (FEU 4 = vertical, larger = up).'),
    ('Distance', 'nov25/out/distance/distance_distributions.png',
     'November 2025: per-pulse flash charge at 20 cm and at 5 cm from the beam pipe, no target (×1.40).'),
    ('Distance', 'dream_lowhv/out/profile_ratios_distance.png',
     'February DREAM: 20 cm / 55 cm profile ratios (B4C, Pb).'),
    ('Distance', 'hv_current/figures/cmp_dist_co2_6c_B4C.png',
     'February supply current: 55 cm against 20 cm, Ar/CO2 6 mm, B4C (0.45 ± 0.22).'),
    ('Drift field', 'hv_current/figures/cmp_field_may_neiso_Det-3.png',
     'May Det-3, Ne/iso 16 mm: charge per proton against resist voltage at drift 0, 100, 300 and 600 V.'),
    ('Drift field', 'hv_current/figures/cmp_field_he6_84_89.png',
     'February He/Eth 6 mm: charge per proton at drift 500, 1000 and 1500 V.'),
    ('Gas', 'hv_current/figures/gas_overview.png',
     'February and May supply current: flash charge per 10¹² protons against resist voltage for each gas.'),
    ('Simulation', 'g4_configs/figures/gas.png',
     'Geant4: flash primaries per gas, also divided by the primaries of a MIP crossing the gap.'),
    ('Simulation', 'g4_configs/figures/distance.png',
     'Geant4: flash charge against the distance of the chamber from the beam axis, capsule and no target.'),
    ('Simulation', 'g4_configs/figures/gap_scan.png',
     'Geant4: flash charge against drift gap (drop-in cathode), proportional to the gap.'),
    ('Simulation', 'g4_configs/figures/depth_profile.png',
     'Geant4: charge per mm against distance from the mesh.'),
    ('Readout', 'nov25/out/sipm/sipm_recovery.png',
     'November 2025: SiPM baseline after the flash (direct to the gain-2 stage); back at baseline after 8–10 ms.'),
]


def inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r'`([^`]+)`', r'<code>\1</code>', t)
    t = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', t)
    t = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'\1', t)  # links to FINDINGS are repo-relative; keep the text only
    return t


def md_to_html(md: str) -> str:
    """Small Markdown subset: headings, paragraphs, nested lists, pipe tables, bold, code."""
    out, para, lines, i = [], [], md.splitlines(), 0
    def flush():
        if para:
            out.append('<p>' + inline(' '.join(para)) + '</p>'); para.clear()
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            flush(); i += 1; continue
        m = re.match(r'^(#+)\s+(.*)', ln)
        if m:
            flush(); lvl = min(len(m.group(1)) + 1, 4)
            out.append(f'<h{lvl}>{inline(m.group(2))}</h{lvl}>'); i += 1; continue
        if ln.startswith('|'):
            flush(); rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')]); i += 1
            out.append('<table><tr>' + ''.join(f'<th>{inline(c)}</th>' for c in rows[0]) + '</tr>')
            for r in rows[2:]:
                out.append('<tr>' + ''.join(f'<td>{inline(c)}</td>' for c in r) + '</tr>')
            out.append('</table>'); continue
        if re.match(r'^\s*(-|\d+\.)\s', ln):
            flush(); items = []  # (indent, ordered, text)
            while i < len(lines) and lines[i].strip():
                m2 = re.match(r'^(\s*)(-|\d+\.)\s+(.*)', lines[i])
                if m2:
                    items.append([len(m2.group(1)), m2.group(2) != '-', m2.group(3)])
                else:
                    items[-1][2] += ' ' + lines[i].strip()
                i += 1
            stack = []
            for ind, ordered, text in items:
                while stack and stack[-1][0] > ind:
                    out.append('</li></%s>' % stack.pop()[1])
                if not stack or stack[-1][0] < ind:
                    tag = 'ol' if ordered else 'ul'; stack.append((ind, tag)); out.append(f'<{tag}><li>')
                else:
                    out.append('</li><li>')
                out.append(inline(text))
            while stack:
                out.append('</li></%s>' % stack.pop()[1])
            continue
        para.append(ln.strip()); i += 1
    flush()
    return '\n'.join(out)


CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;
     color:#1d2433;line-height:1.5;font-size:15px}
h1{font-size:1.6em;margin-bottom:.2em} h2{margin-top:1.6em;border-bottom:1px solid #d8dde6;padding-bottom:.2em}
table{border-collapse:collapse;margin:1em 0;font-size:.92em} td,th{border:1px solid #d8dde6;padding:.3em .5em;
     vertical-align:top} th{background:#f2f4f8;text-align:left} code{background:#f2f4f8;padding:0 .2em;border-radius:3px}
figure{margin:1.2em 0;border:1px solid #e3e7ee;padding:.6em;border-radius:6px} figure img{max-width:100%}
figcaption{font-size:.9em;color:#444;margin-top:.4em} .meta{color:#666;font-size:.9em}
"""


def build(out: Path):
    figdir = out / 'figures'; figdir.mkdir(parents=True, exist_ok=True)
    md = (HERE / 'README.md').read_text()
    md = re.sub(r'^# .*\n', '', md, count=1)
    body = md_to_html(md)
    figs, missing, section = [], [], None
    for part, rel, cap in FIGURES:
        src = WORK / rel
        if not src.exists():
            missing.append(rel); continue
        name = rel.replace('/', '__')
        shutil.copy2(src, figdir / name)
        if part != section:
            figs.append(f'<h3>{html.escape(part)}</h3>'); section = part
        figs.append(f'<figure><img src="figures/{name}" alt="{html.escape(rel)}"><figcaption>{html.escape(cap)} '
                    f'<span class="meta">({html.escape(rel)})</span></figcaption></figure>')
    stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>γ-flash: what the earlier n_TOF tests add</title><style>{CSS}</style></head><body>
<h1>γ-flash: what the November 2025, February 2026 and May 2026 tests add</h1>
<p class="meta">Generated {stamp} by ntof_gamma_flash/earlier_tests/make_report.py from README.md and the five parts'
tables and figures. Companion of the July–August γ-flash report.</p>
{body}
<h2>Figures</h2>
{''.join(figs)}
</body></html>"""
    (out / 'report.html').write_text(page)
    print(f'wrote {out / "report.html"} ({len(FIGURES) - len(missing)} figures)')
    for m in missing:
        print('  missing figure:', m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args()
    out = a.out or (WORK / 'report' if WORK.parent.exists() else HERE / 'report_out')
    build(out)


if __name__ == '__main__':
    main()
