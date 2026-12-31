"""apply_budget.py <in flash.json> <out> -- puts the refereed simulated points (final_ref.json) into the chart 'budget' of results_page/data/flash.json"""
import json,sys,os
L=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/final_ref.json')); D=json.load(open(sys.argv[1]))
for r in D['budget']['rows']:
    if 'simulated' in r['name']:
        q=L['none' if 'no target' in r['name'] else 'b4c' if 'disc' in r['name'] else 'he']; m,s=q['sim'],q['stat']; print(r['name'],r['v'],'->',m); r.update(v=float(f'{m:.3g}'),lo=float(f'{m-s:.3g}'),hi=float(f'{m+s:.3g}'),label=f'{m:.1f}')
json.dump(D,open(sys.argv[2],'w'),separators=(',',':'),ensure_ascii=False)
