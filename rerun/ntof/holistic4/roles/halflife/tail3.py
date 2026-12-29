"""tail3.py -- does the assumed share of 12B in the low sample change the lifetime or the tail? (p2/p0 fixed at .7 ... 1.1)"""
import re; src=open('tail.py').read()
import tail; from tail import *; setE(corrected(None))
for x in(.7,.8,.9,1.,1.1):
    ns={'__name__':'t'}; exec(compile(src.replace('(p[2]/p[0]-1)/.3',f'(p[2]/p[0]-{x})/.003'),'t','exec'),ns); ns['base'].H[...]=base.H
    print('12B share x',x,end=' '); o=ns['go']('  '); T=o[3]; tm=(T[1:]+T[:-1])/2; g=o[2]; print('     tail/t^-4 at 26,32,40,46:',[round(g[j:j+4].sum()/powr(T,4.,20.)[j:j+4].sum()/(g[:4].sum()/powr(T,4.,20.)[:4].sum()),2) for j in(6,12,20,26)],'p2/p0',round(o[4][2]/o[4][0],2))
o=go('base'); print('base p2/p0',o[4][2]/o[4][0])
