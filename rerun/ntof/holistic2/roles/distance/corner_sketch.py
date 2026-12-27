# Plan of the four chambers, drawn to scale from the whiteboard steps (440 mm frames, CAD)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
W=440; T=35
# inner box: x from C front (0) to A front (X), y from B front (0) to D front (Y); means of the two steps of a pair
sD,sB,sA,sC=31.0,31.5,32.7,34.6; X=W-(sD+sB)/2; Y=W-(sA+sC)/2
f,(ax,b)=plt.subplots(1,2,figsize=(12,6.2),gridspec_kw=dict(width_ratios=[1.35,1]))
C='#4c78a8 #f58518 #54a24b #b279a2'.split()
def draw(a):
    a.add_patch(Rectangle((X,Y-W),T,W,fc=C[0],alpha=.55,ec='k'))      # A right: top end on D, passes B
    a.add_patch(Rectangle((X-W,-T),W,T,fc=C[1],alpha=.55,ec='k'))     # B bottom: right end on A, passes C
    a.add_patch(Rectangle((-T,0),T,W,fc=C[2],alpha=.55,ec='k'))       # C left: bottom end on B, passes D
    a.add_patch(Rectangle((0,Y),W,T,fc=C[3],alpha=.55,ec='k'))        # D top: left end on C, passes A
    a.set_aspect('equal'); a.axis('off')
draw(ax)
for t,x,y in (('A',X+T/2,Y/2),('B',X/2,-T/2),('C',-T/2,Y/2),('D',X/2,Y+T/2)): ax.text(x,y,t,ha='center',va='center',fontsize=16,weight='bold')
ar=dict(arrowstyle='<->',color='k')
ax.annotate('',(X*.62,0),(X*.62,Y),arrowprops=ar); ax.text(X*.62+6,Y*.3,'B–D\n40.8 cm',fontsize=11)
ax.annotate('',(0,Y*.62),(X,Y*.62),arrowprops=ar); ax.text(X*.12,Y*.62+7,'A–C  40.9 cm',fontsize=11)
for t,x,y,h in (('3.1 cm: D past A',X+18,Y+T+10,'center'),('3.27 cm: A past B',X+T+6,-20,'left'),('3.15 cm: B past C',-18,-T-22,'center'),('3.46 cm: C past D',-T-6,Y+14,'right')): ax.text(x,y,t,ha=h,fontsize=11,color='#c02020')
ax.set_xlim(-190,X+190); ax.set_ylim(-75,Y+75); ax.set_title('Seen from above, to scale')
draw(b); b.set_xlim(X-95,X+85); b.set_ylim(-85,95)
b.text(X-60,-T/2,'B',fontsize=16,weight='bold',va='center'); b.text(X+T/2,55,'A',fontsize=16,weight='bold',ha='center')
b.annotate('',(X+T+9,0),(X+T+9,Y-W),arrowprops=dict(arrowstyle='<->',color='#c02020',lw=1.6)); b.plot([X-5,X+T+14],[0,0],'--',color='#c02020',lw=1)
b.text(X+T+13,-17,'3.27 cm',color='#c02020',fontsize=12,va='center')
b.annotate('front face of B',(X-40,0),(X-85,32),arrowprops=dict(arrowstyle='->'),fontsize=11)
b.annotate('end of A',(X+T/2,Y-W),(X-10,-68),arrowprops=dict(arrowstyle='->'),fontsize=11)
b.set_title('Corner A–B: how far A sticks out past the front of B')
f.tight_layout(); f.savefig('fig_corner_steps.png',dpi=130)
