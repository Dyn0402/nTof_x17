"""r2/q1.py -- pair table with match's time: |dtb| of late data pairs and beam-off pairs in strata"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/pairs'); from lib import *
def pairs(d):
    d=d[d.n==2].sort_values('q_total',ascending=False); d=d.assign(ch=d.x_split_child.fillna(False).astype(bool)|d.y_split_child.fillna(False).astype(bool),lc=d.low_charge.fillna(False).astype(bool),nst=np.minimum(d.x_n_strips,d.y_n_strips)); g=d.groupby(['ev','arm']); p=g.agg(k=('tb','size'),ms=('ms','first'),run=('run','first'),q1=('q_total','first'),q2=('q_total','last'),t1=('tb','first'),t2=('tb','last'),ch=('ch','any'),lc=('lc','any'),c3=('cut300','all'),x1=('x_local','first'),x2=('x_local','last'),y1=('y_local','first'),y2=('y_local','last'),d1=('dca_source_mm','first'),d2=('dca_source_mm','last')).reset_index(); p=p[p.k==2]; p['dt']=p.t2-p.t1; p['r']=p.q2/p.q1; p['sep']=np.maximum(abs(p.x1-p.x2),abs(p.y1-p.y2)); return p
if __name__=='__main__':
    E=np.array([0,20,40,60,80,120,160,240,320,400,480,560,640,760]); B=pairs(pd.read_parquet('r2/pairs_tb_beam.parquet')); B=B[B.ms.between(25,76)]; C=pairs(pd.read_parquet('r2/pairs_tb_cosmic.parquet'))
    for a in 'AC':
        b,c=B[B.arm==a],C[C.arm==a]; print('====',a,'edges',E.tolist())
        for l,mb,mc in (('all',b.k>0,c.k>0),('t0<=300',b.c3,c.c3),('t0<=300 no child',b.c3&~b.ch,c.c3&~c.ch),('child',b.c3&b.ch,c.c3&c.ch),('q2/q1<.5',b.c3&(b.r<.5),c.c3&(c.r<.5)),('q2/q1>.5',b.c3&(b.r>=.5),c.c3&(c.r>=.5)),('low charge',b.c3&b.lc,c.c3&c.lc)):
            for n,x in (('beam',b[mb]),('cosm',c[mc])): h=np.histogram(abs(x.dt),E)[0]; print(f'{l:18s}{n} N={len(x):5d} per 20ns/%:',(100*h/len(x)/np.diff(E)*20).round(1), 'sign +',round((x.dt>0).mean(),2))
