"""elem.py -- per element: captures for the whole missing part (3He, 823 per 7e12), mass at .57 m (near efficiency) and at 1 m (shell efficiency), photons per cascade, late activity in the bars at saturation (1-4.5 MeV pulses per 7e12, decay photons only) -> elem.csv"""
from fit import *
MISS={'none':118,'3He':823}; FL57={'none':12,'3He':29}; FL1={'none':(3,10),'3He':(8,41)}   # thermal-equivalent captures fluence per cm2 and 7e12 (metal/room10)
#      A, sigma b, [(nuclide, half-life, fraction of captures, [(E, I)])]
D={11:(22.99,.53,[('24Na','15 h',1.,[(1.369,1.),(2.754,1.)])]),13:(26.98,.231,[('28Al','2.24 min',1.,[(1.779,1.)])]),14:(28.09,.171,[('31Si','2.6 h',.019,[(1.27,.0005)])]),16:(32.06,.53,[('none','-',0,[])]),17:(35.45,33.5,[('38Cl','37 min',.0031,[(1.642,.32),(2.168,.42)])]),19:(39.1,2.1,[('42K','12.4 h',.047,[(1.525,.18)])]),20:(40.08,.43,[('49Ca','8.7 min',.0047,[(3.084,.92),(4.07,.08)])]),22:(47.87,6.09,[('51Ti','5.8 min',.0015,[(.93,.05)])]),24:(52.,3.05,[('51Cr','27.7 d',.22,[]),]),25:(54.94,13.3,[('56Mn','2.58 h',1.,[(.847,.99),(1.811,.27),(2.113,.14)])]),26:(55.85,2.56,[('59Fe','44 d',.0014,[])]),28:(58.69,4.49,[('65Ni','2.5 h',.0034,[(1.115,.15),(1.482,.24)])]),29:(63.55,3.78,[('66Cu','5.1 min',.18,[(1.039,.09)]),('64Cu','12.7 h',.82,[(1.346,.005)])]),30:(65.4,1.11,[('65Zn','244 d',.34,[(1.116,.5)])])}
bar=lambda s: np.einsum('p,pjk->j',m.w[s],Pt[s][:,:,iP(1.,5.)])/m.w[s].sum(); near,sh=np.flatnonzero(cl=='near'),np.flatnonzero(cl=='shell'); bn=bar(near); O=[]; al=None
for z,(A,sg,dec) in D.items():
    if z==30: e1=e2=np.nan; L=[]
    else:
        e1,e2=[(m.w[s]*m.per_point(z)[0][s]).sum()/m.w[s].sum() for s in(near,sh)]; L=lev.cascades(z,20000,np.random.default_rng(4))
    act=[1e0*f*sum(I*bn[int((E-.5)/.25)] for E,I in g) for _,_,f,g in dec]; ac=MISS['3He']/e1*np.array(act); k=6.022e26/A*sg*1e-24
    hi=[c for c in L if max(c)>3.5] if len(L) else []; O.append(dict(el=lev.SY.get(z,'Zn'),capt_near=MISS['3He']/e1,capt_1m=MISS['3He']/e2,kg57=MISS['3He']/e1/(k*FL57['3He']),kg1m_lo=MISS['3He']/e2/(k*41),kg1m_hi=MISS['3He']/e2/(k*8),kg1m_none=MISS['none']/e2/(k*10),n_ph=np.mean([sum(np.array(c)>.5) for c in hi]) if hi else np.nan,nuclide=' '.join('%s (%s, %.2g)'%d[:3] for d in dec),late_pulses=' '.join('%.0f'%a for a in ac)))
O=pd.DataFrame(O); O.to_csv('elem.csv',index=False); print(O.round(1).to_string())
