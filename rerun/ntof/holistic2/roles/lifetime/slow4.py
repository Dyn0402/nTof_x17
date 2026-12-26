"""slow4.py -- as slow3, but an earlier pulse may also change the yield of the present one (terms q*index_8 and q*index_16) ; the four time slices of the triggers fitted together: additive activity (constant in Hz) + multiplicative change m (same in all slices) -> slow4.csv"""
exec(open('slow3.py').read().split('IX={}; I=')[0]); I8,I16,I28=[index(tw,t,q,x)[s] for x in(T8,T16,T28)]; Q=Z['q'][s]; rows=[]
for nm,y,lv in(('plastic 60-79',Pl[s],.019),('walls 60-79',Wl[s],.019)):
    for lab,X in(('no interaction',np.stack([Q,Q**2,I8,I16,I28],1)),('interaction q x earlier',np.stack([Q,Q**2,I8,I16,I28,Q*I8,Q*I16],1))):
        b,e,dv,c,_=poisg(y,G,X,live=lv); rows.append(dict(rate=nm,model=lab,A8=b[2],e8=e[2],A16=b[3],e16=e[3],A28=b[4],e28=e[4],m8=b[5]/b[0] if len(b)>5 else 0,em8=e[5]/b[0] if len(b)>5 else 0,m16=b[6]/b[0] if len(b)>5 else 0,em16=e[6]/b[0] if len(b)>5 else 0,dev=dv))
for nm in('nL','nH'):
    sl=((20,30),(30,45),(45,60),(60,79)); Y=np.concatenate([Z[nm][s][:,j] for j in range(4)]); lv=np.repeat([(b-a)/1e3 for a,b in sl],len(Q)); GG=np.concatenate([np.unique(Z['run'][s],return_inverse=True)[1]*4+j for j in range(4)]); r=[Z[nm][s][:,j].sum()/Q.sum()/((b-a)/1e3) for j,(a,b) in enumerate(sl)]; sh=np.repeat(r,len(Q)); T4=lambda v:np.tile(v,4)
    J=[np.where(np.repeat(range(4),len(Q))==j,T4(Q),0) for j in range(4)]; J2=[np.where(np.repeat(range(4),len(Q))==j,T4(Q**2),0) for j in range(4)]
    for lab,ex in(('additive only',[T4(I8),T4(I16)]),('multiplicative only',[sh*T4(Q*I8),sh*T4(Q*I16)]),('both',[T4(I8),T4(I16),sh*T4(Q*I8),sh*T4(Q*I16)])):
        X=np.stack(J+J2+ex,1)*lv[:,None]; b,e,dv,c,_=poisg(Y,GG,X,live=1.); d=dict(rate='triggers '+nm[1],model=lab,dev=dv); v=list(zip(b[8:],e[8:]))
        if lab!='multiplicative only': d.update(A8=v[0][0],e8=v[0][1],A16=v[1][0],e16=v[1][1])
        if lab!='additive only': d.update(m8=v[-2][0],em8=v[-2][1],m16=v[-1][0],em16=v[-1][1])
        rows.append(d)
R=pd.DataFrame(rows); R['dev']-=R.groupby('rate').dev.transform('min'); R.to_csv('slow4.csv',index=False); print(R.round(3).to_string())
