"""dropcheck.py -- which mechanics parts were in the geometry, from the capture tallies (a part that captured a neutron was placed). Union over all jobs of a geometry."""
import glob,gzip,re,csv,os,collections,concurrent.futures as cf
P=[l.split(',')[0] for l in open(os.path.expanduser('~/CLionProjects/MX17_Full_Geant_room/data/geometry/ntof_mechanics_g4.csv')) if ',' in l and not l.startswith(('name','#'))]
DROP=sorted({m for l in open('logs/ht3.log') for m in re.findall(r'mechanics: (\w+) \(\w+\) overlaps',l)})
def rd(f): return {r['name'] for r in csv.DictReader(gzip.open(f,'rt')) if r['name'].startswith('Mech_')}
def one(a):
    s=set()
    for f in a[1]: s|=rd(f)
    return a[0],len(a[1]),s
G=collections.defaultdict(list)
for s in('main','july','wrap','mains2','var2'):
    for f in glob.glob(f'eos/{s}/*_tally.csv.gz'): b=os.path.basename(f); G[s+' '+re.sub(r'(_e\d|_th)?_\d+_tally.csv.gz','',b)].append(f)
print('parts in the file',len(P),'dropped locally',len(DROP),collections.Counter(re.sub(r'_\d+','',x) for x in DROP)); print('kinds',collections.Counter(re.sub(r'_\d+$','',x) for x in P))
with cf.ProcessPoolExecutor(4) as ex:
    for g,n,s in ex.map(one,sorted(G.items())):
        have={x[5:] for x in s}; pl=[x for x in P if 'plate' in x]; print(f'{g:22s} jobs {n:3d} mech parts with captures {len(have):3d} | of the 30 dropped ones seen: {len(have&set(DROP))} | plates missing: {[x for x in pl if x not in have]} | other parts without a capture: {len([x for x in P if x not in have and x not in DROP and x not in pl])}')
