import sys; sys.argv=['ana.py',sys.argv[1]]; import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('ana.py').read())
n={e:len(t) for e,t in T}; s['m']=m; s['n']=pd.Series(n); b=pd.cut(s.m,[0,.5,.6,.75,1,1.5,9]); print(arm,'any good track in the event'); print(s.groupby(b,observed=False).n.agg(['size',lambda x:(x>0).mean()]).round(3).T.to_string())
D=[]
for e,t in T:
    z=s.loc[e]
    if z.m>.6:
        for X,Y in t: D.append((z.tu,z.tv,z.ke,FR['x'][2]*X['tan_theta'],FR['y'][2]*Y['tan_theta'],FR['x'][0]*X['p0']+FR['x'][1]-z.um,FR['y'][0]*Y['p0']+FR['y'][1]-z.vm))
print(pd.DataFrame(D,columns=['tu','tv','ke','mu','mv','dx','dy']).round(2).to_string())
