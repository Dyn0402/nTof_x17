src=open('caps.py').read().split("if __name__")[0]; exec(src); np.set_printoptions(linewidth=200,precision=3,suppress=True); print(E[:9])
for a in 'AC':
    for cl in (('par',),('ded',)):
        q=res(cl,0)[a]; print(a,cl,'net',q[0][:8],'late',q[2][:8],'P',R[a,cl[0]]['P'])
