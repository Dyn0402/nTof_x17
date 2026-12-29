"""inner.py -- share of the hardware-edge triggers from plastic+liquid+vessel ('inner') that P(wall | plastic 3-9 MeV) asks for, for old and new P, with wall and chamber shares from the far tracks, and for xs's compositions. Uses xs's classes (escale scale without sheet), pwall_fit.py. -> inner.csv, classes.csv"""
import sys,io,contextlib,numpy as np,pandas as pd; sys.argv=['x','new']
src=open('/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/pwall_fit.py').read().split('OUT=[c for c')[0]; exec(src)
AR=list('ABCD'); C={c:{a:Q[c,a] for a in AR} for c in TG}; pd.DataFrame([dict(cls=c,arm=a,hw=v[0],n39=v[1],p39=v[2],P=v[2]/v[1],n39_per_hw=v[1]/v[0]) for c in TG for a,v in C[c].items()]).to_csv('classes.csv',index=False)
D=pd.read_csv('pfit.csv'); D=D[D.E=='3-9'].set_index(['arm','win']); PD={a:{'old':D.loc[(a,'w12'),['P45','P_c45','P_t25','P_t30']].astype(float).to_numpy(),'new':D.loc[(a,'w40'),['P45','P_c45','P_t25','P_t30']].astype(float).to_numpy()} for a in AR+['all']}
CGm=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/geant/field/production.csv').set_index('cls').carbon_g; IN=['plastic','liquid','lsvessel']; R=[]
def tot(c,ls): return sum(C[c][a] for a in ls)
for ar in ['all']+AR:
    ls=AR if ar=='all' else [ar]; cp=tot('caps',ls); cp=cp/cp[0]
    for comp,w in dict(carbon={c:CGm[c] for c in IN},plastic_only=dict(plastic=1.),halo=dict(plastic=85.6,liquid=129.6,lsvessel=52.5)).items():
        I=sum(w[c]*tot(c,ls) for c in w); I=I/I[0]
        for wc,(sw,sc) in dict(tracks=(.0072,.0571),track_carbon=(.0181,.0551),even=(.0336,.0085),none=(0,0)).items():
            W_=tot('wall',ls); W_=W_/W_[0]; Ch=tot('chamber',ls); Ch=Ch/Ch[0]
            def P(i): v=(1-i-sw-sc)*cp+i*I+sw*W_+sc*Ch; return v[2]/v[1]
            g=np.linspace(0,.5,5001); p=np.array([P(i) for i in g]); o=dict(arm=ar,inner_comp=comp,wallcham=wc,P_at_093=P(.093),P_at_10=P(.10))
            for k in('old','new'):
                for n,v in zip(('raw','c45','t25','t30'),PD[ar][k]): i=np.interp(-v,-p,g); o[f'{k}_{n}']=i
            o['tot_new_t25']=o['new_t25']+sw+sc; R.append(o)
R=pd.DataFrame(R); R.to_csv('inner.csv',index=False); pd.set_option('display.width',250); print(R[(R.arm=='all')|((R.inner_comp=='carbon')&(R.wallcham=='tracks'))].round(3).to_string()); print(pd.read_csv('classes.csv').groupby('cls')[['hw','n39','p39']].sum().assign(P=lambda d:d.p39/d.n39,r=lambda d:d.n39/d.hw).round(4))
