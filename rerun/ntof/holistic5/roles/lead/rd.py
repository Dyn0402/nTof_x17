"""rd.py tag[,tag..] ... : track length in lead by part group and L_eff = v*t, neutrons 2-100 eV; per 7e12 p and per unit ln E"""
import sys,glob,re,numpy as np,pandas as pd; D='/media/ucla/work/ntof_pass2/holistic5/lead/'
def grp(v): return 'stack' if 'stack' in v else 'exit' if v.startswith('fluka_plug') else 'dump' if v.startswith('fluka_roof') else 'mats' if 'mats' in v else 'slabs4' if re.match('pf_pb_[abcd]$',v) else 'pile'
def load(tags,e0=2,e1=100):
    H=0;n=0;
    for t in tags:
        l=open(D+f'logs/{t}.log').read(); N=int(re.search(r'events (\d+) clusters',l)[1]); S=float(re.search(r'particles per pulse (\S+)',l)[1]); h=pd.read_csv(D+f'sim/{t}.lh'); a,b=round(10*np.log10(e0)),round(10*np.log10(e1)); h=h[(h.ie>=a)&(h.ie<b)]; h['g']=h.vol.map(grp); h['c']=h.cm*S/np.log(e1/e0); n+=N; H=H+h.pivot_table(index='il',columns='g',values='c',aggfunc='sum').reindex(index=range(200),columns=['stack','exit','slabs4','pile','mats','dump']).fillna(0)
    H=H/n; H.index=10.05+.1*H.index; return H
if __name__=='__main__':
    for a in sys.argv[1:]:
        H=load(a.split(',')); print(a,'track length [cm per pulse per ln E]\n',H.sum().round(0).to_dict()); 
        for g in H: 
            if H[g].sum()>0: c=H[g].cumsum()/H[g].sum(); print(f'  {g:7s} Leff 5/16/50/84/95 %:',[round(float(np.interp(q,c,H.index)),2) for q in(.05,.16,.5,.84,.95)])
