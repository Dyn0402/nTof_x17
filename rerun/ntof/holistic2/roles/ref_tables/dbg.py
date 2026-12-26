import re
s=open('flags.py').read(); s=s[:s.index("n=len(q); W=np.zeros")]
exec(s)
p=H[(H.det.between(4,7))&(H.mv>90)&(H.y.abs()<60)].copy(); p['ms']=q.t_since_flash_ns.to_numpy()[p.ev]/1e6; p['b']=q.bunch.to_numpy()[p.ev]; 
print(p.groupby(pd.cut(p.ms,[0,2,5,10,20,30,40,50,60,76])).y.describe().round(1).to_string()); g=p.groupby('b').y; print(pd.DataFrame(dict(m=g.median(),s=g.apply(lambda v:1.48*(v-v.median()).abs().median()),n=g.size())).head(20).round(1).to_string())
print(P.tof.dtype, tf.sub(tf.median()).std().round(1).to_dict())
