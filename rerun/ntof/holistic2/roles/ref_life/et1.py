from et import *
SM=(.3,12.,.05)
print('free g with weak physical prior (30 %, 12 ms, slope +-0.5)')
for t0 in(16,18,20,22,25,28):
    d=prep(ED,(t0,79)); sh(f'from {t0}',fitET(d,smooth=SM)); sh(f'from {t0} A8 free',fitET(d,(11.3,None),smooth=SM)); 
d=prep(ED,(20,79))
sh('sigma 1.0',fitET(d,smooth=(1.,12.,.05))); sh('sigma 0.1',fitET(d,smooth=(.1,12.,.02))); sh('gn 3.5',fitET(d,smooth=SM,gn=3.5)); sh('gn 4.5',fitET(d,smooth=SM,gn=4.5))
sh('cosmic scale free',fitET(d,smooth=SM,cosfree=True)); sh('cosmic scale free, A8 free',fitET(d,(11.3,None),smooth=SM,cosfree=True)); sh('cosmic scale 1 fixed',fitET(d,smooth=SM,kerr=1e-5))
sh('ecap 7.5',fitET(d,smooth=SM,ecap=7.4)); sh('ecap 9.5',fitET(d,smooth=SM,ecap=9.4)); sh('A8 16+-.1',fitET(d,(16.,.1),smooth=SM)); sh('A8 7+-.1',fitET(d,(7.,.1),smooth=SM)); sh('A8 0',fitET(d,(0.,.01),smooth=SM))
sh('raw cosmics',fitET(prep(ED,(20,79),cosm=OFF),smooth=SM)); 
for a in range(4): sh('arm '+'ABCD'[a]+' own A8',fitET(prep(ED,(20,79),bars=(2*a,2*a+1)),(11.3/4,None),smooth=SM,kerr=.02))
for a in range(4): sh('arm '+'ABCD'[a]+' A8/4',fitET(prep(ED,(20,79),bars=(2*a,2*a+1)),(11.3/4,.33),smooth=SM,kerr=.02))
sh('even',fitET(prep(ED,(20,79),runs=RUN%2==0),smooth=SM)); sh('odd',fitET(prep(ED,(20,79),runs=RUN%2==1),smooth=SM))
for c in(0,1): sh(f'type {c}',fitET(prep(ED,(20,79),cls=(c,)),smooth=SM))
