import subprocess,os,sys
Q=[l for l in '''r even
r even u_h=0
q6 even
q6 even u_h=0
r all
q6 all
r odd
r all birks=0
r all kC=0
r all kC=0.05
r all map=1
r all map=2
r all u_mu=0
r all hb=1
r all capt=0
r all u_h=0
r all u_b12=0'''.split('\n')]
for l in Q:
    a=l.split(); subprocess.run([sys.executable,'joint.py']+a[1:],env={**os.environ,'POSE':a[0]},stdout=open('red/f_'+l.replace(' ','_').replace('=','_')+'.txt','w'),stderr=subprocess.STDOUT)
open('red/variants4.done','w').write('x')
