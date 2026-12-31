"""export_capsule.py -- data/capsule.json (height of the 12B electrons) and the two drawings of sections/03_capsule.html (text between <!--svg:NAME--> and <!--/svg-->).
Shapes: ear2_room/parts/build_setup.py; profile: overview_2026-12-27/data/height.json; heights by source: $WORK_DATA/ntof_pass2/holistic9/heights/h2.csv (numbers copied below); beam outlines: holistic7/axes_page/data.json; place: joint fit, role axes of holistic7. Plain python with numpy."""
import json, math, os, re
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); N = os.path.dirname(H); r4 = lambda a: [float(f'{v:.4g}') for v in a]
h = json.load(open(N + '/overview_2026-12-27/data/height.json')); g = {(r['arm'], r['window']): r['s'] for r in h['rows']}; y = h['y']
O = {}
for a in 'ACD':
    O['height_' + a] = dict(type='plot', h=270, aria=f'Height of the capsule electrons in chamber {a}', x=dict(min=-125, max=85, ticks=[-100, -50, 0, 50], label='height [mm]'), y=dict(min=0, max=.18, ticks=[0, .05, .1, .15], label='fraction of tracks per 10 mm'),
        series=[dict(type='line', name='simulated, capsule as drawn', color='ink3', dash=True, x=y, y=r4(g[a, 'closure: whole wrap']), table=True), dict(type='line', name='simulated, 35 mm lower', color='ink', x=y, y=r4(np.interp(np.array(y) + 35, y, g[a, 'closure: whole wrap'], right=0)), table=True), dict(type='points', name='measured, 40 to 75 ms', color=a, x=y, y=r4(g[a, '40-75']))])
# height of the capsule from two kinds of tracks, each compared with its own Geant4 sample; errors from resampling data and simulation (holistic9/heights/h2.py)
S = [('A', '¹²B electrons', -35.4, .5, 'b12'), ('C', '¹²B electrons', -33.5, 1.0, 'b12'), ('D', '¹²B electrons', -36.0, .6, 'b12'), ('A', 'captures, 4–12 ms', -36.7, 1.5, 'cap'), ('C', 'captures, 4–12 ms', -34.8, .7, 'cap')]
O['sources'] = dict(type='rows', aria='Height of the capsule from two kinds of tracks', lab=215, x=dict(min=-42, max=-28, ticks=[-40, -36, -32, -28], label='height of the capsule against the drawn place [mm]'), rows=[dict(name=f'{k}, {a}', v=v, lo=round(v - e, 1), hi=round(v + e, 1), color=c, label=f'−{-v:.1f} ± {e:.1f} mm') for a, k, v, e, c in S])
json.dump(O, open(H + '/data/capsule.json', 'w'), ensure_ascii=False, indent=0)
AL = [(-35, 0), (-34, 3.8), (-31, 7.21), (-27, 9.375), (-21, 10.6), (21, 10.6), (27, 9.375), (31, 7.206), (35, 4.708), (39, 3.621), (51, 3.5)]; GAS = [(-29.5, 0), (-28, 6), (-24, 9.165), (-20, 10), (20, 10), (24, 9.165), (28, 6.3), (32, 3.66), (36, 1.97), (40, 1.03), (50.7, .75)]
CF = [(-35.9, 0), (-34.9, 4.2)] + [(z, r + .9) for z, r in AL[2:-1]] + [(51, 4.4)]
def shape(P, f): q = [f(r, z) for z, r in P] + [f(-r, z) for z, r in P[::-1]]; return 'M' + 'L'.join(f'{a:.1f},{b:.1f}' for a, b in q) + 'Z'
st = lambda f, s='none', w=1, x='': f'style="fill:{f};stroke:{s};stroke-width:{w}{x}"'
def text(x, y, s, a='start', k=0): return f'<text x="{x:.0f}" y="{y:.0f}" text-anchor="{a}"{" class=k" if k else ""}>{s}</text>'
line = lambda x1, y1, x2, y2, c='--ink3', w=1, x='': f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" {st("none", f"var({c})", w, x)}/>'
def arrow(x, y0, y1, c): return line(x, y0, x, y1 + 8, c, 3) + f'<path d="M{x-6},{y1+9}L{x},{y1-3}L{x+6},{y1+9}Z" {st(f"var({c})")}/>'
# 1. section to scale, 4 px per mm
K = 4; X0, Y0 = 150, 226; f = lambda r, z: (X0 + K * r, Y0 - K * z); s = f'<svg viewBox="0 0 420 470" role="img" aria-label="Section of the capsule to scale">'
s += f'<path d="{shape(CF, f)}" {st("var(--ink3)")}/><path d="{shape(AL, f)}" {st("var(--A)")}/><path d="{shape(GAS, f)}" {st("var(--card)")}/><path d="{shape(GAS, f)}" {st("var(--b12)", x=";fill-opacity:.28")}/>'
for r, z, t, u in ((0, 5, '³He gas, about 500 bar', 'bore 20 mm wide'), (10.3, -8, 'aluminium liner', '0.6 mm on the barrel'), (11.4, 17, 'carbon fibre with resin', 'drawn 0.9 mm thick'), (0, -32.3, 'aluminium nose', '5.5 mm in the beam'), (3.2, 46, 'tube to the valve', '')):
    a, b = f(r, z); s += line(a, b, 252, b, '--ink2') + f'<circle cx="{a:.1f}" cy="{b:.1f}" r="2.5" {st("var(--ink)")}/>' + text(258, b + 4, t, k=1) + (text(258, b + 20, u) if u else '')
a, b = f(0, -35.9)[1], f(0, 51)[1]; s += line(62, a, 62, b) + line(56, a, 68, a) + line(56, b, 68, b) + text(54, Y0 + 4, '87 mm', 'end'); s += arrow(150, 440, 388, '--cap') + text(166, 424, 'neutron beam, from below', k=1) + line(20, 455, 20 + 10 * K, 455, '--ink', 2) + text(68, 459, '10 mm') + '</svg>'; SV = dict(section=s)
# 2. place: seen from the south, height against east; 2 px per mm. Lean dz/dy = 0.148 (joint fit)
K2 = 2; X0, Y0 = 190, 150; sl = .148; c, d = math.cos(math.atan(sl)), math.sin(math.atan(sl)); f = lambda r, z: (X0 + K2 * r, Y0 - K2 * z); m = lambda r, z: (X0 + K2 * (-10 + r * c + z * d), Y0 - K2 * (-35 + z * c - r * d))
s = '<svg viewBox="0 0 420 400" role="img" aria-label="Place of the capsule against the drawing">' + line(30, Y0, 390, Y0, '--ink3', 1, ';stroke-dasharray:3 4') + text(392, Y0 - 6, 'middle of the chambers', 'end')
s += f'<path d="{shape(CF, f)}" {st("none", "var(--ink2)", 1.5, ";stroke-dasharray:5 4")}/><path d="{shape(CF, m)}" {st("var(--b12)", "var(--b12)", 1.5, ";fill-opacity:.3")}/>' + text(X0 + 32, Y0 - 62, 'as drawn', k=1)
p, q = m(0, -5); s += line(p, q, 262, q) + text(268, q + 4, 'as measured:', k=1) + text(268, q + 21, '35 ± 3 mm lower,') + text(268, q + 38, '10 mm to the west,') + text(268, q + 55, 'leaning by 7° to 9°')
s += text(30, 378, '← west, chamber C') + text(392, 378, 'east, chamber A →', 'end') + arrow(X0 - 5 * K2, 352, 316, '--cap') + text(196, 342, 'centre of the slow beam') + line(30, 334, 30 + 20 * K2, 334, '--ink', 2) + text(78, 338, '20 mm') + '</svg>'; SV['place'] = s
# 3. top view: beam outlines round the capsule axis, turned by 141.84 deg; slow centre (8.5, 5.2) mm from the joint fit
D = json.load(open(N + '/holistic7/axes_page/data.json')); a = math.radians(141.84); turn = lambda x, z: (-(x * math.sin(a) + z * math.cos(a)), x * math.cos(a) - z * math.sin(a)); slow = (8.5, 5.2); t = turn(*D['shift']); fast = (slow[0] - t[0], slow[1] - t[1]); print('fast', fast, 'shift', t)
K3 = 6.4; X0, Y0 = 170, 250; P = lambda x, z: (X0 + K3 * z, Y0 - K3 * x)          # north (x) up, east (z) right
def outl(C, c0, at): q = []; [q.append(P(at[0] + u, at[1] + v)) for u, v in (turn(x - c0[0], z - c0[1]) for x, z in C)]; return 'M' + 'L'.join(f'{u:.1f},{v:.1f}' for u, v in q) + 'Z'
s = '<svg viewBox="0 0 420 400" role="img" aria-label="Beam and capsule seen from above">'; s += f'<circle cx="{X0}" cy="{Y0}" r="{K3*11.5}" {st("var(--ink3)", x=";fill-opacity:.5")}/><circle cx="{X0}" cy="{Y0}" r="{K3*10.6}" {st("var(--card)", "var(--A)", 3)}/><circle cx="{X0}" cy="{Y0}" r="{K3*10}" {st("var(--b12)", x=";fill-opacity:.25")}/>'
for nm, C, c0, at, col, da in (('slow', D['cont_slow'], D['cs'], slow, '--cap', ''), ('fast', D['cont_fast'], D['cf'], fast, '--open', ';stroke-dasharray:6 4')):
    u, v = P(*at); s += f'<path d="{outl(C[0], c0, at)}" {st("none", f"var({col})", 2.2, da)}/><circle cx="{u:.1f}" cy="{v:.1f}" r="4.5" {st(f"var({col})")}/>'
u, v = P(*slow); w = [K3 * 1.7, K3 * 1.9]; s += line(u - w[0], v, u + w[0], v, '--cap', 1.5) + line(u, v - w[1], u, v + w[1], '--cap', 1.5)
s += line(X0 - 5, Y0, X0 + 5, Y0, '--ink', 1.5) + line(X0, Y0 - 5, X0, Y0 + 5, '--ink', 1.5) + text(X0 - 6, Y0 + 20, 'capsule axis', 'middle', 1) + text(X0, Y0 + 92, '³He bore, 20 mm', 'middle')
s += line(296, 272, 322, 272, '--cap', 2.5) + text(328, 276, 'slow beam', k=1) + line(296, 296, 322, 296, '--open', 2.5, ';stroke-dasharray:6 4') + text(328, 300, 'fast beam', k=1) + text(296, 320, 'half of the neutrons') + text(296, 336, 'are inside each line') + text(30, 40, 'north ↑') + text(30, 58, 'east →') + line(30, 376, 30 + 10 * K3, 376, '--ink', 2) + text(102, 380, '10 mm') + '</svg>'; SV['top'] = s
p = H + '/sections/03_capsule.html'
if os.path.exists(p):
    q = open(p).read()
    for k, v in SV.items(): q, n = re.subn(rf'(<!--svg:{k}-->).*?(<!--/svg-->)', lambda z: z[1] + v + z[2], q, flags=re.S); print(k, n)
    open(p, 'w').write(q)
