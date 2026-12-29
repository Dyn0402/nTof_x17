"""pmodel.py -- Geant4 P(wall | 3-9 MeV) at fixed outside shares with spec's response -> pmodel.csv"""
src=open('final.py').read().split("if __name__=='__main__':")[0]; exec(src); wc=(.0072,.0571); v=lambda c,w:np.array([c[:,0,:5].sum(),c[:,1,:5].sum()])/w; R=[]
for s in(.124,.154,.16,.18,.20,.22):
    r=dict(share=s)
    for n,w in(('track_wc',wc),('mean_wc',(.02,.033))):
        m=s-sum(w); T=(1-s)*v(Q['caps'][1],Q['caps'][0].sum())+m*v(mix(CG,1),mix(CG,0).sum())+w[0]*v(Q['wall'][1],Q['wall'][0].sum())+w[1]*v(Q['chamber'][1],Q['chamber'][0].sum()); r['P_'+n]=T[0]/T.sum(); r['ratio_'+n]=.630/r['P_'+n]
    R.append(r)
R=pd.DataFrame(R); R.to_csv('pmodel.csv',index=False); print(R.round(3).to_string())
