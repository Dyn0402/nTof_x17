"""export_wallcal.py -- position along the wall bars with one calibration per bar: adds the chart "wallpos" to data/scint.json and updates its line in results/scint.json.
Run it after export_scint.py (which writes data/scint.json anew). Reads ntof_scint_stack/wall_bars_errors.csv (fitted on odd run blocks, tested on even ones)."""
import json, os
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); d = pd.read_csv(H + '/../../../ntof_scint_stack/wall_bars_errors.csv'); d = d[d['sel'] == 'all'].set_index('arm').loc[list('ABCD')]
S = [dict(type='points', name=n, color=c, open=o, dx=x, table=True, x=[1, 2, 3, 4], y=[float(v) for v in d[k]]) for n, k, c, o, x in (('one calibration per group', 'group_light', 'ink3', True, -12), ('one per bar, light', 'bar_light', 'D', False, -4), ('one per bar, light and time', 'bar_light_time', 'A', False, 4), ('one per bar, light and time, no track', 'notrack_light_time', 'C', True, 12))]
f = H + '/data/scint.json'; J = json.load(open(f)); J['wallpos'] = dict(type='plot', h=320, aria='error of the position along the wall bars, before and after the calibration of each bar', x=dict(min=.5, max=4.5, ticks=[1, 2, 3, 4], labels=['wall A', 'wall B', 'wall C', 'wall D'], label='SiPM wall'), y=dict(min=0, max=100, label='error of the height, 68 % [mm]'), series=S)
json.dump(J, open(f, 'w'), ensure_ascii=False, separators=(',', ':'))
f = H + '/results/scint.json'; t = open(f).read(); L = json.loads(t); q = next(x for x in L if x['id'] == 'scint-r-position')
q.update(quantity='Position along the wall bars from light and time, 68 % error, one calibration per bar (A, B, C, D)', value=', '.join(f'{v:.0f}' for v in d.bar_light_time) + ' mm', compare='one calibration per group, light only: ' + ', '.join(f'{v:.0f}' for v in d.group_light) + ' mm', status='info', source='ntof_scint_stack/wall_bars.py, wall_bars.csv, wall_bars_errors.csv')
open(f, 'w').write('[\n' + ',\n'.join(json.dumps(x, ensure_ascii=False) for x in L) + '\n]\n'); print(q['value'])
