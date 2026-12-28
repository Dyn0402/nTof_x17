"""edge.py -- full_<set>.npz files of room's floor source (neutrons beside the beam at the last collimator): rn_no_ins (lead in lower pipe), rn_no_nopb (no lead), rn_he_ins"""
import re; s=open('build.py').read(); a,b=s.split("if __name__=='__main__':",1); exec(a)
def halo():
    q=np.load(R+'room/src/S2_rest.npy' if os.path.exists(R+'room/src/S2_rest.npy') else '../../room/src/S2_rest.npy'); k=(q['E']*1e6>=.001)&(q['E']*1e6<2e9)&(q['uz']>0)&(q['pdg']==2112); return float(q['w'][k].sum())
b=b.replace("(('jn','july','july'),('b4h','var2','var2'),('w20','wrap','wrap'))","(('rn_no_ins','mains2','mains2'),('rn_no_nopb','mains2','mains2'),('rn_he_ins','mains2','mains2'))").replace("f[0].rsplit('_',2)[0]==s","f[0].rsplit('_',1)[0]==s").replace("w=N(float(f[3]),float(f[4]))/tot","w=HN/tot"); HN=halo(); print('neutrons per pulse',HN); exec('if 1:'+b)
