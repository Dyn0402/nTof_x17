"""qual.py -- step 1: one slim table of A and C (and D) tracks in triggers, with place match, weights.  cache/q_<arm>.parquet"""
from lib import *; import cr3; from cr2 import mask_tag
if __name__=='__main__':
    for a in 'AC':
        L=[]
        for s in SUBS:
            if RUN[s]<84: continue
            t=pq.read_table(f'cache/t/{s}.parquet',columns=['ev','ded','inten','trig_A','trig_B','trig_C','trig_D','flags','wmv_'+a,'wg_'+a,'tw_'+a,'pmv_'+a]).to_pandas(); t.columns=[c.replace('_'+a,'_o') if c[:2] in('wm','wg','tw','pm') else c for c in t.columns]
            k=pq.read_table(f'cache/k/{s}.parquet',filters=[('arm','==',a)],columns=['ev','ms','tid','gated','point_like','x_local','y_local','tanx','tany','p0_x','p0_y','p0_z','d_x','d_y','d_z','q_rel','q_total','x_q_sum','y_q_sum','x_q_u50','y_q_u50','x_q_u90','y_q_u90','x_q_uend','y_q_uend','x_t0','y_t0','t_arr_ns','t_arr_err_ns','f_min','chi2dof_x','chi2dof_y','chi2_ex' if 0 else 'x_chi2_ex','y_chi2_ex','dca_source_mm','amp_norm','x_cens_frac','y_cens_frac','x_n_strips','y_n_strips']).to_pandas(); k=k[k.gated].drop(columns='gated').merge(t,on='ev')
            sg=1 if a=='A' else -1; u=(sg*332-k.p0_z)/k.d_z; k['m']=(2**np.maximum(k.wg_o,0).astype(int)).to_numpy()&mask_tag(a,(k.p0_x+u*k.d_x).to_numpy()); k['wall']=(k.wmv_o>(18 if a=='A' else 24)); k['ok']=(k.m>0)&k.wall; u=(SRC[1]-k.p0_z)/k.d_z; k['s']=k.p0_x+u*k.d_x-SRC[0]; k['h']=k.p0_y+u*k.d_y; k['own']=k['trig_'+a]; k['si']=np.int16(SI[s]); L.append(k.drop(columns=['m','p0_z','d_x','d_y','d_z']))
        L=pd.concat(L,ignore_index=True); L['in_']=(L.t_arr_ns>cr3.IN[a][0])&(L.t_arr_ns<cr3.IN[a][1]); L['lt']=(L.t_arr_ns>cr3.LT[0])&(L.t_arr_ns<cr3.LT[1])
        for c in L.columns:
            if L[c].dtype=='float64' and c not in('ms',): L[c]=L[c].astype('f4')
        L.to_parquet(f'cache/q_{a}.parquet',index=False); print(a,len(L))
