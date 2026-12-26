"""thr.py -- thresholds for making 12B by neutrons, from mass excesses (AME, MeV)"""
M=dict(n=8.0713,p=7.2890,d=13.1357,t=14.9498,h=14.9312,a=2.4249,B12=13.3694,C12=0.,C13=3.1250,N14=2.8634,N15=.1014,O16=-4.7370,B11=8.6679,Li8=20.9458,N16=5.6839); A=dict(C12=12,C13=13,N14=14,N15=15,O16=16)
for t,o in (('C12','p'),('C13','d'),('N14','h'),('N14','pd'),('N15','a'),('O16','ap')): q=M[t]+M['n']-M['B12']-sum(M[x] for x in o); print(f'{t}(n,{o})12B Q {q:.2f} threshold {-q*(1+1.00866/A[t]):.1f} MeV')
q=M['O16']+M['n']-M['N16']-M['p']; print('O16(n,p)16N threshold %.1f'%(-q*(1+1.00866/16)))
