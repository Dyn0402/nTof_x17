import os; os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
"""blind.py -- hidden factor for every printed lifetime. python blind.py make: draws it once. The factor is never printed before unblinding (UNBLINDED.txt must exist)."""
import os,sys,numpy as np
F='/media/ucla/work/ntof_pass2/holistic2/lifetime/.hidden_factor.npy'
if len(sys.argv)>1 and sys.argv[1]=='make' and __name__=='__main__':
    if os.path.exists(F): sys.exit('exists')
    np.save(F,np.random.default_rng(int.from_bytes(os.urandom(8),'little')).uniform(.93,1.07)); print('drawn')
def bl(tau):
    """blinded lifetime: true fitted lifetime times the hidden factor"""
    return tau*(1. if os.path.exists(os.path.dirname(F)+'/UNBLINDED.txt') else float(np.load(F)))
