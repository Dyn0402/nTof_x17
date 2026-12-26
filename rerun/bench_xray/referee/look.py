"""look.py -- random points of the argon window (0.35-0.56) with a muon: 10 at 490 V, 10 at low voltage -> look_*.png"""
from refcommon import *; import sys; B=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[B,B+'/fit',B+'/select']
import find_blobs as F, low; low.patch(F); import sheet
from matplotlib import pyplot as plt
d=pool(); d=d[d.good&d.mu&d.mb.between(.35,.56)]; t=pd.concat([d[d.S.isin(['A1','A2'])].sample(10,random_state=77),d[d.S.str.startswith('low')].sample(10,random_state=77)]).reset_index(drop=True)
t['strip_x']=t.p_x/.7785; t['strip_y']=t.p_y/.7785; D=sheet.waves(t); t[['row','file','event_id','mb','r_mu','strip_x','strip_y','u','st2f_x','slf_x']].to_csv(O+'look.csv')
for k in range(0,20,10):
    fig,ax=plt.subplots(5,4,figsize=(20,20)); A=ax.reshape(-1,2)
    for a,r in zip(A,t.iloc[k:k+10].itertuples()):
        for b,v in zip(a,'xy'):
            w=D[(r.row,r.file,r.event_id,v)]; s=getattr(r,'strip_'+v); n=np.median(np.abs(w))*1.48; b.imshow(np.arcsinh(w.T/(3*n)),aspect='auto',origin='lower',cmap='RdBu_r',vmin=-5,vmax=5,interpolation='nearest'); h=max(45,min(130,r.r_mu/.78+15)); b.set_xlim(s-h,s+h); b.plot([s],[31],'gv',ms=11,clip_on=False); b.set_title(f'#{r.Index} {v} {r.row}/{r.file}/{r.event_id} m={r.mb:.2f} r={r.r_mu:.0f}')
    fig.tight_layout(); fig.savefig(O+f'look_{k//10}.png',dpi=65)
