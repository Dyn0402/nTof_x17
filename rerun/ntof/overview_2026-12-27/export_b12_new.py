"""export_b12_new.py PART -- decay curve and energy spectrum of 12B behind the page of 30 December -> data/iso_b12.json (part time) and data/b12_spec.json (part spec).
time: the fit of the referee (holistic4/ref4c/h4b.py, from 20 ms), captures subtracted with the measured low-energy pairs. Same code; only the pieces of the fit are returned.
spec: plastic spectrum at 40-74 ms with the energy scale of 29 December (holistic4/response, tube law), against Geant4 without the rear sheet.
Reads $WORK_DATA/ntof_pass2/holistic4. Run with X17_W_STRIP=35.1 PYTHONPATH=<repo>."""
import json, os, sys
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/holistic4/'
RR = lambda a: [None if not np.isfinite(x) else float(f'{x:.5g}') for x in np.asarray(a, float).ravel()]
def out(n, d): json.dump(d, open(f'{HERE}/data/{n}.json', 'w'), separators=(',', ':')); print(n, {k: (len(v) if hasattr(v, '__len__') else v) for k, v in d.items()})
if sys.argv[1] == 'time':
    s = open(W + 'ref4c/h4b.py').read(); a = 'if res: return tm,o.fun[:nn],n'; assert s.count(a) == 1
    s = s.replace(a, "p=o.x; KM=K0*(1+.01*p[5])+(a8+p[3]*ea)*D['x8']*f8; e=(p[0]+p[2]*q8r*p[7])*S*expo(T,p[1]); f(p); cap=p[2]*(tm/20)**p[6]*(yn-KL(p[3],p[4])-q8r*p[7]*S*expo(T,p[1])); v=vn+(p[2]*(tm/20)**p[6])**2*vy\n    if res: return dict(tm=tm,raw=D['n'],n=n,K=KM,e=e,cap=cap,v=v,tau=p[1],nb=D['nb'],m=n-o.fun[:nn]*np.sqrt(v),q8=q8r,R=p[2])")
    ns = {'__name__': 'h4b'}; exec(compile(s, 'h4b', 'exec'), ns)
    q = ns['fit'](t=(20, 79), res=True); print('tau', q['tau'], 'T1/2', q['tau'] * np.log(2)); assert abs(q['tau'] - 29.22) < .02
    c = np.abs(q['e'] + q['K'] + q['cap'] - q['m']).max() / q['m'].min(); print('closure of the pieces', c); assert c < 1e-6
    old = json.load(open(f'{HERE}/data/old/iso_b12_dec27.json')); t = np.array(old['t']); L = np.array(old['L'], float); k = np.array([L[np.argmin(abs(t - x))] for x in q['tm']]) / q['raw']; print('normalisation: mean, rms/mean', k.mean(), k.std() / k.mean()); k = k.mean()
    out('iso_b12', dict(t=old['t'], L=old['L'], L_e=old['L_e'], tf=RR(q['tm']), const=RR(q['K'] * k), b12=RR(q['e'] * k), cap=RR(q['cap'] * k), sub=RR((q['n'] - q['K'] - q['cap']) * k), sub_e=RR(np.sqrt(q['v']) * k), tau=float(q['tau'])))
else:
    os.chdir(W + 'response'); sys.path.insert(0, os.getcwd()); import resp as RP; os.chdir('../spec'); sys.path.insert(0, os.getcwd()); sys.argv = ['x']; import closure as C
    E = np.array([3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 10, 11, 12, 13]); C.EB = E
    class Tube:
        def f(s, L, b): return RP.mV(np.asarray(L) * 1., b, 'prod', dk=1.)
        def ab(s, b): return RP.ab(b)
    N, e, Na, bd, o2, fs = C.run(Tube(), None, .18, case='B2'); print({c: round(N[c] / N['hw'], 3) for c in C.CUT})
    d = sum(v[0] for v in o2.values()); s2 = np.sqrt(sum(v[1]**2 for v in o2.values())); n0 = N['hw']; sim = sum(v[2] * n0 + fs * v[3] for v in o2.values()); w = np.diff(E)
    print(np.c_[E[:-1], d / w, s2 / w, sim / w, d / sim].round(4)); out('b12_spec', dict(E=RR(E), data=RR(d / w), err=RR(s2 / w), sim=RR(sim / w), outside=RR(sum(fs * v[3] for v in o2.values()) / w)))
