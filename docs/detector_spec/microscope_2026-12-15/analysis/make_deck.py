"""Slide note: what the Saclay microscope photos tell us about the MX17 boards.

Reads measure.csv, circles.csv, mesh.csv and figures/ written by measure.py, circles.py, mesh.py and make_figures.py.
Writes analysis/mx17-microscope-photos.html. Publish with
  python3 ~/PycharmProjects/dylan-cern-site/scripts/add-note.py <html> --slug mx17-microscope-photos --force --deploy
"""
import csv
import datetime as dt
import io
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import mlib  # noqa: E402
sys.path.insert(0, os.path.expanduser(os.environ.get('SLIDEDOC_DIR', '~/PycharmProjects/dylan-cern-site/scripts')))
import slidedoc as sd  # noqa: E402

ASPECT = 1.006
OUT = mlib.OUT
FIG = OUT / 'figures'
REPO = 'docs/detector_spec/microscope_2026-12-15'


def rd(name):
    return list(csv.DictReader(open(OUT / name)))


def ycorr(v, ang):
    a = np.radians(float(ang))
    return float(v) / np.hypot(np.cos(a), ASPECT * np.sin(a))


def jpeg(path, w=1800):
    im = Image.open(path).convert('RGB')
    if im.width > w:
        im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, 'JPEG', quality=86)
    return b.getvalue()


M = rd('measure.csv')
C = {r['name']: r for r in rd('circles.csv')}
MESH = rd('mesh.csv')
strips = [r for r in M if r['kind'] == 'strip']
pads = [r for r in M if r['kind'] == 'pad']
for r in strips + pads:
    r['P'] = ycorr(r['pitch_um'], r['angle'])
    r['W'] = ycorr(r['pair_width_um'], r['angle'])
    r['d'] = dt.datetime.strptime(r['taken'], '%Y-%m-%d %H:%M')
jun = [r for r in strips if r['d'].month == 6]
early = [r for r in strips if r['d'].month < 6]
jan = [r for r in strips if r['d'].month == 1]
aprmay = [r for r in strips if r['d'].month in (4, 5)]
rng = lambda v, f='{:.0f}': f'{f.format(min(v))}–{f.format(max(v))}'
junP, junW = rng([r['P'] for r in jun]), rng([r['W'] for r in jun])
junG = rng([r['P'] - r['W'] for r in jun])
eP = np.mean([r['P'] for r in early]); eS = np.std([r['P'] for r in early])
janW, amW = np.mean([r['W'] for r in jan]), np.mean([r['W'] for r in aprmay])
padx = [r['P'] for r in pads if abs(float(r['angle'])) < 45]
pady_raw = [float(r['pitch_um']) for r in pads if abs(float(r['angle'])) >= 45]

D = sd.Deck('MX17 boards under the microscope',
            'Strip pitch and width, pillars, mesh and HV contact measured on 75 Saclay microscope photos')

# ---------------------------------------------------------------- 1 cover
D.slide('cover', sd.kicker('MX17 construction · Saclay microscope photos · 2026-12-15')
        + sd.p('⚠ DISPUTED: by eye the strip pitch is smaller than the pad pitch, so the June 780 µm result below is very probably wrong. Being redone.', 30, sd.DRED, 600)
        + sd.title(f'Production Resistive Strips: ~{np.mean([r["W"] for r in jun]):.0f} µm on 780 µm',
                   'Not 550 on 800 (our table), not 100 on 488 (Stephan, tbc)')
        + sd.row(sd.bignum('75', 'microscope photos', sd.DBLUE, 'Sep 2025 → Jun 2026, 9 sessions'),
                 sd.bignum('3', 'June photos, two boards', sd.DGREEN, f'pitch {junP} µm, width {junW} µm'),
                 sd.bignum('3', 'strip prints seen', sd.DRED, 'Jan, Apr–May, Jun'), gap=96),
        notes=f"""<p>On 2026-12-15 Stephan gave us 75 photos from the Saclay measuring microscope. They show the MX17
readout boards, the resistive layer and the bulk from September 2025 to June 2026. Each file stores the microscope's
pixel size and stage position, so we can measure lengths directly on the photos.</p>
<p>The production resistive strips, photographed on two boards in June 2026, are {junW} µm wide at the foot on a
{junP} µm pitch. The pitch is the 780 µm pad pitch. Our old table (550 µm on 800 µm) is wrong in both numbers.
Stephan's note (100 µm on 488 µm, "tbc") is wrong too, but 488 µm agrees with the measured width.</p>
<p>Full write-up: <code>{REPO}/FINDINGS.md</code>. Scripts: <code>{REPO}/analysis/</code>. Photos and outputs: EOS
<code>/eos/experiment/ntof/data/x17/mx17_construction/microscope_2026-12-15/</code>.</p>""", dark=True, short='Cover')

# ---------------------------------------------------------------- 2 timeline
sessions = [
    ('2025-09-04', 'Bare boards', 'mx17 1, MX17 2: pads under the polyimide, no resistive layer'),
    ('2025-10-23', 'Plain resist, brushing', 'brush and foam tests on a plain resistive layer'),
    ('2025-11-07', 'Test bulk B1', 'pillars through the mesh, two cuts through a pillar'),
    ('2026-01-13', 'Sanding test', 'plain resistive layer, from a start point'),
    ('2026-01-20', 'Narrow strips', 'drops, breaks, spikes; boards mx17 1, MX17 2, mx17 8, pcb 2/3/4'),
    ('2026-04-29', 'Strips, sanded', "board 'mx4'"),
    ('2026-05-06', 'Strips at HV bus', 'the 5 May board: six strip-to-bus contacts'),
    ('2026-06-10', 'Production print', "board 'pcb1': strips, HV junction"),
    ('2026-06-11', 'June bulk', 'pillars under the mesh; 18 Jun: under the mesh'),
]
t0 = dt.date(2025, 8, 15)
t1 = dt.date(2026, 7, 1)
W, H = 1664, 520
x = lambda d: 40 + (dt.date.fromisoformat(d) - t0).days / (t1 - t0).days * (W - 80)
g = [sd.line(40, 260, W - 40, 260, sd.MUT, 3)]
for m in range(0, 11):
    yy, mm = (2025 + (8 + m) // 12, (8 + m) % 12 + 1)
    xd = x(f'{yy}-{mm:02d}-01')
    g.append(sd.line(xd, 252, xd, 268, sd.MUT, 2))
    g.append(sd.T(xd, 296, dt.date(yy, mm, 1).strftime('%b %y'), 20))
for k, (d, lab, tip) in enumerate(sessions):
    xd = x(d)
    up = k % 2 == 0
    yl = (110 if k % 4 == 0 else 190) if up else (370 if k % 4 == 1 else 450)
    col = sd.GREEN if d.startswith('2026-06') else (sd.ORANGE if d[5:7] in ('04', '05') else
                                                    (sd.BLUE if d.startswith('2026-01') else sd.GREY))
    g.append(sd.line(xd, 260, xd, yl + (12 if up else -28), col, 2))
    g.append(f'<circle cx="{xd:.1f}" cy="260" r="10" fill="{col}"{sd.tipattr(d + ": " + tip)}/>')
    g.append(sd.T(xd, yl, lab, 24, sd.INK, weight=600, tip=d + ': ' + tip))
    g.append(sd.T(xd, yl + (-26 if up else 28), d[5:].replace('-', '/'), 19))
D.slide('timeline', sd.title('75 Photos, Sep 2025 → Jun 2026',
                             'Dates from the file times (the microscope saves each photo); hover the dots')
        + sd.svg(W, H, ''.join(g), 'timeline')
        + sd.legend([('bare boards, plain resist, test bulk', sd.GREY, 'dot'), ('Jan strips', sd.BLUE, 'dot'),
                     ('Apr–May strips', sd.ORANGE, 'dot'), ('June production', sd.GREEN, 'dot')]),
        notes="""<p>Each photo is a TIF file written by the microscope, and its modification time is the moment the
photo was saved. The copy to the USB stick kept these times, and every folder name that carries a date agrees with
them. The photos fall in nine sessions.</p>
<p>The board names are Stephan's and are not consistent ("mx17 1", "pcb 1", "pcb1"). We cannot tell which board became
which chamber. The five chambers were bulked between 12 and 24 June 2026.</p>
<p>Two boards were photographed bare on 4 September 2025. The paper says that the boards were delivered in November
2025. Either these were prototypes or the delivery came in parts.</p>""",
        foot='Hover a dot or a label for what was photographed', short='Timeline')

# ---------------------------------------------------------------- 3 how we measure
prof_png = OUT / 'measure' / 'strip_64_+1.png'
D.slide('method', sd.title('Strip Feet → Pitch and Width', 'One production photo (10 Jun, 1.97 µm/px): rotated, averaged along the strips')
        + sd.row(sd.img(jpeg(prof_png, 1400), w=1000, h=640,
                        tip='Top: photo rotated so the strips are vertical. Bottom: mean profile across the strips. Red lines: the strip feet.'),
                 sd.col(sd.callout('Foot = paste meets flat polyimide → sharpest edge', sd.BLUE),
                        sd.callout('Width at the foot, flanks included', sd.BLUE),
                        sd.callout('Pitch = straight-line fit of the feet', sd.BLUE),
                        sd.callout(f'Scale checked on the 780 µm pads: x to 0.1 %', sd.GREEN), gap=28, w=600), gap=56),
        notes=f"""<p>We rotate each photo so that the strips are vertical. The angle is the one that makes the profile
across the strips sharpest. We then average the photo along the strips. The foot of a strip is the place where the
paste meets the flat polyimide, and it is the sharpest edge of the profile. Each foot was marked by eye on the profile
and then moved to the largest gradient within ±20 µm (<code>analysis/measure.py</code>; check plots in
<code>analysis/measure/</code>).</p>
<p>The width is therefore the width at the foot, including the sloped flanks. The flat top of a strip is narrower. The
pitch is a straight-line fit of the foot positions against the strip number, with the left and right feet sharing one
slope.</p>
<p>The microscope stores a pixel size of 3.95, 1.97 or 0.66 µm, one for each objective. On the 780 µm readout pads
the 3.95 µm/px objective gives {', '.join(f'{v:.1f}' for v in padx)} µm along the image x axis and
{', '.join(f'{v:.1f}' for v in pady_raw)} µm along y. The mesh of the November test bulk shows the same difference. So
the x scale is right to 0.1 %, and a pixel is 0.6 % longer in y than in x. All lengths along y are divided by 1.006.
The 1.97 and 0.66 µm/px objectives are not checked independently.</p>""",
        foot=f'Photo: prod 10 juin/pcb1/piste avant poncage 2.tif · {REPO}/analysis/measure.py', short='Method')

# ---------------------------------------------------------------- 4 pitch and width vs time
x0 = dt.datetime(2026, 1, 1)
day = lambda d: (d - x0).total_seconds() / 86400
colr = lambda r: sd.GREEN if r['d'].month == 6 else (sd.ORANGE if r['d'].month in (4, 5) else sd.BLUE)
P1 = sd.Plot(810, 560, x=(0, 182, 'lin'), y=(640, 830, 'lin'), xlabel='Date (2026)', ylabel='Strip pitch (µm)',
             title='Pitch')
P2 = sd.Plot(810, 560, x=(0, 182, 'lin'), y=(50, 600, 'lin'), xlabel='Date (2026)', ylabel='Strip width at the foot (µm)',
             title='Width')
months = [(day(dt.datetime(2026, m, 1)), dt.date(2026, m, 1).strftime('%b')) for m in range(1, 8)]
for P in (P1, P2):
    P.xticks(months)
P1.yticks([(v, str(v)) for v in range(650, 831, 50)])
P2.yticks([(v, str(v)) for v in range(100, 601, 100)])
P1.hline(780, sd.GREY, dash=None, label='pad pitch 780', anchor='start')
P1.hline(800, sd.RED, label='old table 800', anchor='start')
P2.hline(550, sd.RED, label='old table 550', anchor='start')
P2.hline(488, sd.PURPLE, label="Stephan's 488", anchor='start', where='below')
P2.hline(100, sd.PURPLE, label="Stephan's 100", anchor='start')
for r in strips:
    tipP = f"{r['file']}\\n{r['taken']}, {r['px_um']} µm/px\\npitch {r['P']:.1f} ± {r['pitch_err_um']} µm over {r['n_periods']} strips"
    tipW = f"{r['file']}\\n{r['taken']}\\nwidth {r['W']:.0f} µm, gap {r['P'] - r['W']:.0f} µm"
    P1.points([day(r['d'])], [r['P']], colr(r), tips=[tipP.replace('\\n', '\n')])
    P2.points([day(r['d'])], [r['W']], colr(r), tips=[tipW.replace('\\n', '\n')])
P1.text(8, 815, f'Jan–May {eP:.0f} ± {eS:.0f}  →  Jun {junP}', 24, sd.INK, weight=600)
P2.text(8, 430, 'wider each print', 24, sd.INK, weight=600)
D.slide('pitch', sd.title('Pitch Changed in June: 685 → 780 µm', 'Every photo with ≥ 2 straight strips; y lengths corrected for the pixel aspect')
        + sd.row(P1.svg('pitch'), P2.svg('width'), gap=44)
        + sd.legend([(f'Jan (~{janW:.0f} µm wide)', sd.BLUE, 'dot'), (f'Apr–May (~{amW:.0f} µm)', sd.ORANGE, 'dot'),
                     (f'Jun production ({junW} µm)', sd.GREEN, 'dot')]),
        notes=f"""<p>Two strip patterns appear. From January to early May the pitch is {eP:.0f} ± {eS:.0f} µm, which is
not the pad pitch. In June it is {junP} µm, which is the 780 µm pad pitch within the calibration and fit errors.</p>
<p>The width changed at each print. The January strips are about {janW:.0f} µm wide and break up into drops in many
places. The April and May strips are about {amW:.0f} µm wide. The June strips are {junW} µm wide, with gaps of {junG} µm.
They cover about 62 % of the area.</p>
<p>A second check needs no calibration. In the two June photos that show the vias of the pads, each gap between strips
sits over a column of vias, 6–38 µm from the middle of the gap, with no drift from gap to gap. Therefore the June strips
have the pad pitch to about 2 %, and at the places photographed each strip lies over the boundary between two pad
columns. In the January and May photos that show pads, the strips drift across the pads, as a 685 µm pitch should.</p>
<p>A 488 µm strip on a 780 µm pitch leaves a 292 µm gap, which agrees with the measured gap. We therefore propose to
Stephan that his "488 µm" is the width of the production strips, on a 780 µm pitch.</p>""",
        foot=f'{len(strips)} photos · hover a point for the file and fit · {REPO}/analysis/measure.csv', short='Pitch & width')

# ---------------------------------------------------------------- 5 evolution photos
D.slide('evolution', sd.title('Three Prints, Same Scale', 'Same 3.95 µm/px objective, same 2.5 × 1.9 mm field')
        + sd.img(jpeg(FIG / 'fig_strip_evolution.png'), w=1664, h=560),
        notes="""<p>The three photos use the same objective and are shown at the same scale. Panel (a), 20 January 2026,
board MX17 2: narrow strips with a neck and a break in the middle strip. Panel (b), 29 April, board "mx4": wider,
straight strips after sanding, with sanding scratches on the polyimide. Panel (c), 10 June, production board "pcb1":
wide domed strips. The pads below show as darker rectangles in the gaps.</p>
<p>Figure file for the technical note: <code>figures/fig_strip_evolution.png</code> (and .pdf).</p>""",
        foot='Candidate figure for the technical note: fig_strip_evolution', short='Three prints')

# ---------------------------------------------------------------- 6 production
D.slide('production', sd.title(f'Production Strip: {np.mean([r["W"] for r in jun]):.0f} µm Strip, {np.mean([r["P"] - r["W"] for r in jun]):.0f} µm Gap',
                               'Left: 10 Jun, pcb1, 1.97 µm/px. Right: 18 Jun, a pillar left on the strips after removing the mesh')
        + sd.img(jpeg(FIG / 'fig_production_strips.png'), w=1664, h=640),
        notes="""<p>Panel (a) is the clearest photo of the production strips. The orange lines are the strip feet found by
the measurement. The dark disc in each gap is a via of the pad below, seen through the polyimide. The gaps sit over the
via columns.</p>
<p>Panel (b) shows a bulk pillar that stayed on the board when the mesh was removed, with the imprint of the mesh in it.
The pillar covers parts of three strips. Its footprint is about 1.0 mm across, larger than the 0.6 mm of the bulk mask.</p>
<p>This is the best single figure for the resistive layer in the technical note: <code>figures/fig_production_strips</code>.</p>""",
        foot='Candidate figure for the technical note: fig_production_strips (best single figure)', short='Production strip')

# ---------------------------------------------------------------- 7 pillars
pil = [('Nov 25 test bulk, from below', float(C['pillar_bot_nov']['diameter_um']), sd.BLUE, C['pillar_bot_nov']['file']),
       ('Nov 25 test bulk, from above', float(C['pillar_top_nov']['diameter_um']), sd.BLUE, C['pillar_top_nov']['file']),
       ('Jun 26, cap top (from above)', float(C['pillar_topin_jun_b']['diameter_um']), sd.GREEN, C['pillar_topin_jun_b']['file']),
       ('Jun 26, rim from below', float(C['pillar_bot_jun_b']['diameter_um']), sd.GREEN, C['pillar_bot_jun_b']['file']),
       ('Jun 26, left on the board', float(C['pillar_on_pcb_jun']['diameter_um']), sd.GREEN, C['pillar_on_pcb_jun']['file']),
       ('Jun 26, outer ring (from above)', float(C['pillar_top_jun_b']['diameter_um']), sd.GREEN, C['pillar_top_jun_b']['file'])]
PP = sd.Plot(1664, 390, x=(0, 1200, 'lin'), y=(-0.6, len(pil) - 0.4, 'lin'), xlabel='Pillar diameter (µm)',
             margin=(48, 30, 80, 380))
PP.xticks([(v, str(v)) for v in range(0, 1201, 200)])
PP.yticks([(k, lab) for k, (lab, *_r) in enumerate(pil)])
for k, (lab, v, c, src) in enumerate(pil):
    tp = sd.tipattr(lab + f': {v:.0f} µm' + chr(10) + src)
    PP.raw(f'<rect x="{PP.X(0):.1f}" y="{PP.Y(k) - 15:.1f}" width="{PP.X(v) - PP.X(0):.1f}" height="30" fill="{c}"{tp}/>')
    PP.text(v + 15, k - 0.12, f'{v:.0f}', 21, sd.INK)
for xv, lab, c, dy, anc in ((500, "Stephan's note 500", sd.GREY, 34, 'end'), (600, 'mask 600', sd.GREY, 10, 'end'),
                           (670, "'bot 670'", sd.PURPLE, 10, 'start'), (940, "'top 940'", sd.PURPLE, 10, 'middle')):
    top = PP.Y(len(pil) - 0.4)
    PP.raw(sd.line(PP.X(xv), PP.Y(-0.6), PP.X(xv), top - dy + 8, c, 2.5, '8 6'))
    PP.raw(sd.T(PP.X(xv) + {'end': 6, 'start': -6, 'middle': 0}[anc], top - dy, lab, 20, c, anchor=anc, weight=600))
cov = lambda d: np.pi / 4 * d ** 2 / 4.68 ** 2 * 100
D.slide('pillars', sd.title('Pillars Larger Than the 0.6 mm Mask', 'Circle fits to the pillar edges; dashed: mask, Stephan\'s note (grey), his file-name labels (purple)')
        + sd.img(jpeg(FIG / 'fig_bulk_pillars.png', 1800), w=1664, h=310) + PP.svg('pillars'),
        notes=f"""<p>We fit circles to the edges of the pillars (<code>analysis/circles.py</code>; overlays in
<code>analysis/circles/</code>). The mesh adds scatter to the edge points, so each diameter is good to roughly ±20 µm.
A June pillar seen from above has a flat top of about 0.69 mm and a dark ring around it out to about 1.05 mm. Seen from
below it has a bright rim of 0.75–0.77 mm. Stephan's labels in the file names, "top 940" and "bot 670", fall between our
edges. They are probably his own crosshair readings on an edge we cannot identify.</p>
<p>Every definition gives a pillar larger than the 0.6 mm of the bulk Gerber and the 0.5 mm of Stephan's note. On the
4.68 mm grid of the Gerber, pillars of 0.6 mm cover {cov(0.6):.1f} % of the area, 0.77 mm cover {cov(0.77):.1f} % and
1.0 mm cover {cov(1.0):.1f} %. The pillar spacing cannot be measured, since the field never holds two pillars.</p>
<p>Panel (c) of the photo is a cut through a pillar of the November 2025 test bulk, with the mesh running through it.
Measured perpendicular to the mesh, the pillar is about 220 µm and 245 µm thick in the two cuts. The mesh is about
130–150 µm from one face and about 90 µm from the other. This agrees with two 75 µm photoresist layers under the mesh
(the 150 µm gap) and one above it. The cut is seen at an angle, so these numbers are good to about ±20 µm, and we cannot
tell which face touched the board.</p>""",
        short='Pillars')

# ---------------------------------------------------------------- 8 HV contact
D.slide('hvcontact', sd.title('Strip-to-Bus Contact: May Fragile, June Full Width',
                              'Where the strips meet the copper HV bus at their ends ("rac" in May, "jonction HT" in June)')
        + sd.img(jpeg(FIG / 'fig_hv_junction.png'), w=1664, h=520)
        + sd.row(sd.callout('May: paste on the bus stops short of the copper step → contact only along the step edge', sd.RED, 26),
                 sd.callout('June: strips run over the step at full width, fillet along the foot', sd.GREEN, 26), gap=48),
        notes="""<p>The resistive strips get their HV from a copper bus at their two ends. The bright, smooth region is
very probably the Ni/Au bus, judging from the folder names and its surface. The darker, scratched region is the
polyimide. The stage positions place the six May photos along one edge of the board, over 54 mm.</p>
<p>In May (panel a) the paste on the bus ends in a rounded tip just before the copper step. The strip on the polyimide
starts with a fillet against the step. The two parts touch only along the top edge of the step, so a small shrinkage of
the paste can open the contact. In June (panels b and c) the strips run over the step at their full width, and a
continuous fillet of paste lies along the foot of the step.</p>
<p>This is the mechanism behind the failure mode in Paper I, a resistive strip "broken at the step from the copper HV
contact down to the board". A January photo shows the repair of that time, strips ending in silver paste (next slide).</p>""",
        foot='Candidate figure: fig_hv_junction', short='HV contact')

# ---------------------------------------------------------------- 9 defects
D.slide('defects', sd.title('Development Boards: Drops, Breaks, Sparks', 'January 2026, 3.95 µm/px')
        + sd.img(jpeg(FIG / 'fig_defects.png'), w=1664, h=740),
        notes="""<p>(a) A narrow January strip breaking into drops. (b) Necks and partial breaks. (c) A spark that burned
across three strips on pcb 3 ("lightning strike kills strips"). (d) A large resistive spot joining two strips. (e)
Strips ending in silver paste, the repair at the HV contact. Here the pads are visible, and the 685 µm strip pitch
visibly drifts across the 780 µm pads. (f) Possible spark marks on a board with a plain resistive layer.</p>
<p>Two more findings from the plain resistive layers of October 2025 and January 2026. First, the layer has 50–250
pinholes per mm², mostly below 15 µm, and 8–11 per mm² larger than 20 µm (<code>analysis/pores.py</code>). Second, two
photos of the same spot on board mx17 8 are focused 44 µm apart, on the top and the bottom of a resistive spike. A spike
that high removes almost a third of the 150 µm gap, which is why the resistive layer was sanded.</p>""",
        short='Defects')

# ---------------------------------------------------------------- 10 mesh
PM = sd.Plot(1000, 560, x=(-0.5, 6.5, 'lin'), y=(62.5, 66, 'lin'), ylabel='Mesh period (µm)', title=None,
             margin=(24, 30, 120, 110))
labs = []
order = sorted(set((r['idx'], r['taken'], r['note']) for r in MESH), key=lambda t: (t[1], t[0]))
for k, (idx, taken, note) in enumerate(order):
    rr = [r for r in MESH if r['idx'] == idx]
    vals = sorted(float(r['period_um']) for r in rr)
    c = sd.BLUE if taken.startswith('2025') else sd.GREEN
    PM.points([k, k], vals, c, tips=[f"{note}\n{r['file']}\nwire direction {r['direction_deg']}°: {float(r['period_um']):.2f} µm"
                                     for r in sorted(rr, key=lambda r: float(r['period_um']))])
    labs.append((k, taken[5:].replace('-', '/') + ('*' if rr[0]['px_um'].startswith('1.9') else '') + f' #{idx}'))
PM.xticks(labs)
PM.yticks([(v, f'{v:.1f}') for v in np.arange(63, 66.1, 0.5)])
PM.hline(63.5, sd.GREY, label='400 wires per inch = 63.5', anchor='start', where='below')
PM.text(-0.3, 65.8, 'June: one direction ~1.5–3 % longer', 24, sd.INK, weight=600)
D.slide('mesh', sd.title('Mesh: 400 Wires per Inch, June Stretched', 'Fourier period along each wire direction, two points per photo')
        + sd.row(PM.svg('mesh'), sd.col(sd.legend([('Nov 2025 test bulk', sd.BLUE, 'dot'), ('June 2026 bulk', sd.GREEN, 'dot')]),
                                         sd.p('* 1.97 µm/px objective (not calibrated)', 22, sd.MUT), gap=24, w=560), gap=60),
        notes="""<p>The mesh period comes from the Fourier transform of each photo, one value per wire direction
(<code>analysis/mesh.py</code>). On the November 2025 test bulk it is 63.5–63.6 µm in both directions, which is 400 wires
per inch. On the June bulk it is 63.2–64.2 µm along one direction and 64.6–65.4 µm along the other. This means the June
mesh appears to be stretched by about 1.5–3 % along one direction.</p>
<p>At the 12 N/cm tension each 19 µm wire carries about 270 MPa, which is close to the yield stress of annealed 316
steel. Straightening of the weave or a small plastic stretch could therefore explain it. We have not checked this
interpretation. The wire diameter and the opening cannot be measured at these resolutions.</p>""",
        foot=f'{REPO}/analysis/mesh.csv · hover a point for the photo', short='Mesh')

# ---------------------------------------------------------------- 11 close
D.slide('close', sd.kicker('Limits and questions') + sd.title('What the Photos Cannot Tell Us')
        + sd.row(sd.col(sd.p('No measurement of', 30, sd.DINK, 600),
                        sd.p('• strip thickness (focus height not reproducible)', 26, sd.DINK),
                        sd.p('• sheet resistance', 26, sd.DINK),
                        sd.p('• which board → which chamber', 26, sd.DINK),
                        sd.p('• pillar spacing, mesh wire and opening', 26, sd.DINK), gap=14, w=760),
                 sd.col(sd.p('For Stephan', 30, sd.DINK, 600),
                        sd.p('• Strips 488 µm on 780 µm? A–E all this print?', 26, sd.DINK),
                        sd.p('• Jan–May 685 µm screen = TomoMu?', 26, sd.DINK),
                        sd.p("• 'top 940', 'bot 670': which edge?", 26, sd.DINK),
                        sd.p('• Boards on 4 Sep 2025: prototypes or the eight?', 26, sd.DINK), gap=14, w=760), gap=80),
        notes=f"""<p>The Z position of the focus is not reproducible between objectives (offsets of 0 to 51 µm on the same
spot), and no June photo pairs the top of a strip with the polyimide at the same objective. Therefore we have no
measurement of the strip thickness. The photos show the June print on two boards only. The five chambers were bulked
from 12 to 24 June, so they very probably carry it, but this needs Stephan's confirmation.</p>
<p>What changes in our documents: <code>spec.py</code>, the detector-spec page and the construction dossier now carry
the measured strips and pillars. Paper I v2 still says 100 µm on 488 µm and draws 550 on 800 in Fig. 3. It also says the
boards were delivered in November 2025. These are proposed to Dylan and Stephan, not edited.</p>""",
        dark=True, short='Limits')

out = D.write(OUT / 'mx17-microscope-photos.html', note_meta=dict(
    title='MX17 boards under the microscope',
    summary=f'DISPUTED (strip pitch being redone). 75 Saclay microscope photos, Sep 2025 – Jun 2026: production resistive strips {junW} µm on {junP} µm (the pad pitch), '
            'an earlier 685 µm screen, pillars larger than the mask, the mesh, and the strip-to-HV-bus contact.',
    tags='x17, mx17, detector, construction', date='2026-12-15'))
print(out, f'{out.stat().st_size / 1e6:.1f} MB')
