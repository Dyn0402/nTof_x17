import pandas as pd,sys
pd.set_option('display.width',250); D={k:pd.read_csv(f).set_index('bar') for k,f in [a.split('=') for a in sys.argv[1:]]}
for c in ['chi2','x_b12','x_cs','x_y','x_h','x_mu','x_gs','g_src','fcapt','Nb','mV3.5','mV8']:
    print(c); print(pd.DataFrame({k:d[c] for k,d in D.items() if c in d}).T.round(3).to_string())
