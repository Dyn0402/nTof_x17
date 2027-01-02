"""extra.py -- effect of 2.5 % on the energy scale; sums with the other gain reference; shares of the bars"""
from common import *; import t2; G0=dict(t2.S); R=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/holistic11/roles/data11/data_time.csv'); B=pd.read_csv('data_bars.csv')
for tg in RUNS:
    D=load(tg); o=[]
    for f in(1.,1.025,.975): t2.S={'g_'+tg:G0['g_'+tg]*f}; o.append(t2.counts(D,tg,'mul',0)[0].sum(0)+t2.counts(D,tg,'mul',1)[0].sum(0))
    for a,b in((0,10),(10,16),(16,27)): x=[v[a:b].sum() for v in o]; print(tg,'%5.0f-%5.0f us'%(TB[a],TB[b]),'scale +2.5 %%: %.3f  -2.5 %%: %.3f'%(x[1]/x[0],x[2]/x[0]))
    for a,b in((0,10),(6,10),(10,16)):
        for c in('parasitic','dedicated'):
            q=R[(R.target==tg)&(R.pulse_type==c)].iloc[a:b]; print('   %5.0f-%5.0f'%(TB[a],TB[b]),c,'final %.1f stat %.1f syst %.1f | edge->3.5-9 MeV reference %.1f | no gain correction, pile-up only %.1f | raw %.1f'%(q.count_per_7e12.sum(),(q['stat']**2).sum()**.5,q.syst.sum(),(q.hi_ref_count/(1+q.pileup_share)).sum(),(q.uncorrected/(1+q.pileup_share)).sum(),q.uncorrected.sum()))
    x=B[(B.target==tg)]; x=x.assign(w=np.digitize(x.lo_us*1.001,[10,178,1000,2e4])); y=x.groupby(['w','bar']).rate.sum().unstack(); print((y.div(y.sum(1),axis=0)).round(3).to_string())
