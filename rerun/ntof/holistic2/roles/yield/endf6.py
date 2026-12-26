"""endf6.py -- minimal ENDF-6 reader: MF3 cross sections and MF6 product yields for one residual"""
import numpy as np
def num(s):
    s=s.strip()
    if not s: return 0.
    try: return float(s)
    except ValueError:
        i=max(s.rfind('+'),s.rfind('-')); return float(s[:i]+'e'+s[i:])
class T:
    def __init__(s,f):
        s.S={}
        for l in open(f):
            if len(l)<75: continue
            mf,mt=int(l[70:72]),int(l[72:75])
            if mt: s.S.setdefault((mf,mt),[]).append(l[:66])
    def c(s,l): return [num(l[i:i+11]) for i in range(0,66,11)]
    def tab1(s,L,i):
        h=s.c(L[i]); nr,np_=int(h[4]),int(h[5]); i+=1; v=[]; 
        for k in range(-(-2*nr//6)): v+=s.c(L[i+k])
        i+=-(-2*nr//6); w=[]
        for k in range(-(-2*np_//6)): w+=s.c(L[i+k])
        i+=-(-2*np_//6); w=np.array(w[:2*np_]).reshape(-1,2); return h,w[:,0],w[:,1],i
    def xs(s,mt): h,E,y,_=s.tab1(s.S[3,mt],1); return E/1e6,y*1e3
    def products(s,mt):
        """list of (ZAP, E MeV, yield) of a MF6 section"""
        L=s.S[6,mt]; n=int(s.c(L[0])[4]); i=1; out=[]
        for k in range(n):
            h,E,y,i=s.tab1(L,i); za,law=int(h[0]),int(h[3]); out.append((za,E/1e6,y)); i=s.skip(L,i,law)
        return out
    def skip(s,L,i,law):
        def lst(i): h=s.c(L[i]); n=int(h[4]); return h,i+1+-(-n//6)
        def tab2(i): h=s.c(L[i]); nr=int(h[4]); return int(h[5]),i+1+-(-2*nr//6)
        if law in(0,3,4): return i
        if law in(1,2,5):
            n,i=tab2(i)
            for _ in range(n): _,i=lst(i)
            return i
        if law==6: return i+1
        if law==7:
            n,i=tab2(i)
            for _ in range(n):
                m,i=tab2(i)
                for _ in range(m): *_,i=s.tab1(L,i)
            return i
        raise ValueError(law)
if __name__=='__main__':
    from digi import cum
    for f,want in(('006_C_012',{5012,5013,3008,3009,7012,2006,2008,4011}),('008_O_016',{7016,5012,3008,3009,7012,6016,6015,5013}),('007_N_014',{7012,5012,3008,7013}),('005_B_011',{3008,4011})):
        t=T(f'xs/{f}.endf'); print(f)
        for mt in(103,107,28,104):
            if (3,mt) in t.S: E,s=t.xs(mt); print('  MT',mt,'E',E[0].round(1),E[-1].round(0),'peak',s.max().round(1),'I',cum(E,s,lo=1).round(2))
        if (6,5) in t.S:
            E5,s5=t.xs(5)
            for za,E,y in t.products(5):
                if za in want or za>2004: g=np.geomspace(max(E[0],5),E[-1],3000); s=np.interp(g,E,y)*np.interp(g,E5,s5); print('  MT5',za,'E',E[0].round(1),E[-1],'peak',s.max().round(2),'at',g[s.argmax()].round(0),'I',np.trapezoid(s,np.log(g)).round(2))
