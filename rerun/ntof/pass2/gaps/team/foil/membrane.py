"""membrane.py -- can a 50 um Kapton + 9 um Cu foil held at 30 mm on the lip be ~3.5 mm lower 26 mm inside? taut and slack cases, SI units; E(Kapton) 3 GPa, E(Cu) 117 GPa, nu 0.33"""
import numpy as np
nu=.33; t1,t2=50e-6,9e-6; E1,E2=3e9,117e9; A=E1*t1+E2*t2; L=.4002; a=L/2
z1,z2=t1/2,t1+t2/2; zn=(E1*t1*z1+E2*t2*z2)/A; D=(E1*(t1**3/12+t1*(z1-zn)**2)+E2*(t2**3/12+t2*(z2-zn)**2))/(1-nu**2)
rho=50e-6*1420+9e-6*8960; g=9.81; print('E t = %.2e N/m  D = %.1e N m  weight %.3f kg/m2 = %.2f Pa  electrostatic at 700 V/30 mm %.4f Pa'%(A,D,rho,rho*g,.5*8.85e-12*(700/.03)**2))
# taut foil, large-deflection dome: p = C E t w0^3/(a^4 (1-nu)), C~2 (square, clamped); profile cos*cos, mean = 0.405 w0
for mean in (.0028,.0035): w0=mean/.405; print('taut dome, mean deficit %.1f mm: centre %.1f mm, pressure %.0f Pa (%.1f mbar), deficit 26 mm from the lip at mid-edge %.1f mm'%(mean*1e3,w0*1e3,2*A*w0**3/(a**4*(1-nu)),2*A*w0**3/(a**4*(1-nu))/100,w0*1e3*np.cos(np.pi*(a-.026)/L)))
for d,w in ((.0035,.026),(.003,.026),(.004,.040)):
    s=np.hypot(w,d)-w; e=2*s/L; F=12*D*d/w**3; k=6*d/w**2
    print('pan, wall %.1f mm over %.0f mm: slope %.2f, extra length %.2f mm per side = %.2f %% of the span; if elastic tension N=%.0f N/m needs p=%.0f Pa; if slack, bending alone: %.2f N/m on the lip = %.1f Pa; curvature radius %.0f mm, Cu strain %.2f %%'%(d*1e3,w*1e3,d/w,s*1e3,100*e,A*e/(1-nu),A*e/(1-nu)*d/w*4*L/L**2,F,F*4/L,1e3/k,100*k*(t1+t2-zn)))
print('peel: a uniform pressure of 1 / 10 Pa pulls on the 3 mm lip with %.2f / %.1f N/m = %.0f / %.0f Pa on the bond'%(L/4,10*L/4,L/4/.003,10*L/4/.003))
# board bowing instead: clamped or simply supported at 205 mm
x=.026+.0057; print('board bow: rise 32 mm inside its support, as a fraction of the centre: simply supported %.2f, clamped %.2f -> 3 mm there needs %.0f / %.0f mm at the centre'%(np.sin(np.pi*x/.41),np.sin(np.pi*x/.41)**2,3/np.sin(np.pi*x/.41),3/np.sin(np.pi*x/.41)**2))
