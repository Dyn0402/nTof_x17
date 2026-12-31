"""export_jura.py -- tables behind the section "Shadow of the Jura" -> data/jura.json. Reads the results of role jura (round 9): cells.json (counts and models per direction), effabs.json (rate against elevation)."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); J = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/holistic9/jura/'
r = lambda v, k=3: [float(f'{x:.{k}g}') for x in np.asarray(v, float)]
d = json.load(open(J + 'cells.json')); E, W = np.array(d['E']), np.array(d['W']); eb = np.array(d['EB']); x = (eb[1:] + eb[:-1]) / 2; q = W / E; e = q * np.sqrt(1 / W + 1 / E)
az = [(np.degrees(np.arctan2(-1., -s)) + 1.1) % 360 for s in d['NX']]; s = d['sky']; k = [i for i, a in enumerate(s['az']) if az[-1] <= a <= az[0]]; OUT = {}
cells = [[round(az[i + 1], 1), round(az[i], 1), float(eb[j]), float(eb[j + 1]), round(float(q[i, j]), 2)] for i in range(5) for j in range(9) if eb[j] < 20]
OUT['map'] = dict(type='heat', h=340, aria='muons from the west divided by muons from the east, against direction', x=dict(min=round(az[-1], 1), max=round(az[0], 1), ticks=[250, 260, 270, 280, 290], unit='°', label='direction in the west, from north through east [°]'), y=dict(min=0, max=20, ticks=[0, 5, 10, 15, 20], label='height above the horizon [°]'),
    cells=cells, min=.3, max=1.1, label='muons from the west / from the east', map='seq', series=[dict(type='line', name='skyline of the Jura from the height model', color='limit', width=3, x=[s['az'][i] for i in k], y=r([s['el'][i] for i in k]))])
for n, i in (('north', 1), ('south', 3)):
    OUT[n] = dict(type='plot', h=280, aria='west over east against height above the horizon', x=dict(min=0, max=26, ticks=[0, 5, 10, 15, 20, 25], unit='°', label='height above the horizon [°]'), y=dict(min=0, max=1.4, ticks=[0, .5, 1], label='muons from the west / from the east'),
        series=[dict(type='line', name='with the mountains', color='limit', x=r(x), y=r(d['ratio_real'][i])), dict(type='line', name='without mountains', color='ink3', dash=True, x=r(x), y=r(d['ratio_soil'][i])), dict(type='points', name='measured', color='ink', x=r(x), y=r(q[i]), e=r(e[i], 2))]); print(n, round(az[i + 1]), round(az[i]), np.round(q[i], 2))
OUT['chi2'] = dict(type='rows', lab=270, x=dict(min=0, max=250, ticks=[0, 50, 100, 150, 200, 250], label='χ² for 90 cells (smaller is better)'), rows=[dict(name=n, v=v, lo=v, hi=v, color=c, label=str(v)) for n, v, c in (('real skyline', 72, 'good'), ('flat skyline, best height (7°)', 119, 'ink2'), ('no mountains, height shift free', 196, 'ink2'), ('real skyline, north and south swapped', 190, 'limit'), ('real skyline, east and west swapped', 237, 'limit'), ('real skyline, up and down swapped', 237, 'limit'))])
json.dump(OUT, open(H + '/data/jura.json', 'w'), separators=(',', ':'), ensure_ascii=False)
