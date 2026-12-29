from xs import *
import xs
xs.files=lambda c,p: [P2+'/sim/pl_1'] if p=='in' else [HERE+'/sim/t_'+p]
J=xs.crossing(('pl',)); print(J.groupby(['part','arm1','arm2']).wt.sum())
