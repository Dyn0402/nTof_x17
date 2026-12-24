"""As unmix_tracks, but the track yield per trigger of captures relative to 12B is fixed (Geant4 capture 0.1146/arm x eps1 over the measured late 12B yield): the chamber gain is still recovering at 10-20 ms, which free yields wrongly turn into fewer captures."""
import re; s=open('unmix_tracks.py').read()
s=s.replace("p[2]=min(p[2],p[1]) ;","p=np.array([RHO*p[1],p[1],p[1]*.5]);").replace("for lab,sc_ in (('nominal',1.),('B +5%',1.05),('B -5%',.95)):","for RHO in (.4,.5,.6):\n for lab,sc_ in ((f'ratio {RHO}',1.),):").replace("  for beta","  for beta").replace("tracked/trigger C,B={p[0]:.3f},{p[1]:.3f} ","")
s=s.replace("\n 'x'",""); open('_u2.py','w').write(s); 
