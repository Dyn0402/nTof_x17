import json,collections,re,sys
D='/media/ucla/work/ntof_pass2/holistic3/room/'
P=json.load(open(D+'model/parts_all.json')); day=sys.argv[1]
Q=[p for p in P if (p.get('date_from') or '0')<=day<=(p.get('date_to') or '9')]
print(len(P),len(Q))
g=collections.defaultdict(lambda:[0,0,set(),set()])
for p in Q:
    k=(p['group'],re.sub(r'\d+','#','_'.join(p['id'].split('_')[:3])))
    g[k][0]+=1; g[k][1]+=p['kg'] or 0; g[k][2].add(p['material']); g[k][3].add(p['shape'])
for k,v in sorted(g.items()): print(k[0],k[1],v[0],round(v[1],2),','.join(v[2]),','.join(v[3]))
m=collections.Counter(); 
for p in Q: m[p['material']]+=p['kg'] or 0
print({k:round(v,1) for k,v in m.items()})
