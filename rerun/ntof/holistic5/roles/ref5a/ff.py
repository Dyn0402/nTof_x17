"""ff.py -- common free function of time for all targets (fair rival of the hall factor); and the late W against the size of the cold direct beam"""
exec(open('joint.py').read().split("for q,qn in")[0])
for sh in(0,):
  for q in(slice(3,9),slice(0,9)):
    n=q.stop-q.start
    def c(x):
        s=0; f=np.ones(9); f[q]=np.r_[1,x[3:]]
        for i,p in enumerate(PERS):
            d,v,e,ve,g,vg=X_[p]; M=(x[i]*(g[0]+g[1])+e)*f; V=v+(.03*d)**2+ve*f**2+(x[i]*f)**2*(vg[0]+vg[1]); s+=((d-M)**2/V)[q].sum()
        return s
    r=minimize(c,np.r_[1.2,1.6,1.2,np.ones(n-1)],method='Powell',options=dict(maxiter=40000,ftol=1e-9)); print('free common time function',f'{r.fun:.1f} / {3*n-3-(n-1)}',r.x.round(2))
S=[(20,25,34.2,.6,16.69,.92,22.48,1.44,2.0),(25,30,12.42,.5,6.1,.56,9.35,.95,.8),(30,40,7.12,.6,4.88,.5,6.17,1.14,.6),(40,52,1.25,.45,.59,.17,2.69,1.09,.3)]
for P in(1.6,1.,.5): print('direct x',P,[f'{a}-{b}: W {(d-e-.97*P*g)/(.97*w):.2f}+-{np.sqrt(ed**2+(P*eg)**2+(.3*e)**2)/(.97*w):.2f}' for a,b,d,ed,g,eg,w,ew,e in S])
print('data/G4',[f'{a}-{b}: {d/(.97*(g+w)+e):.2f}+-{d/(.97*(g+w)+e)*np.hypot(ed/d,np.hypot(eg,ew)/(g+w)):.2f}' for a,b,d,ed,g,eg,w,ew,e in S])
