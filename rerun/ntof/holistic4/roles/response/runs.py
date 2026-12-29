"""runs.py -- date, file and processing string of the n_TOF runs used here. -> runs.txt"""
import sys; exec(open('/media/ucla/work/ntof_pass2/holistic3/flight/xio.py').read())
import datetime as dt
for r in (224345,224353,224404,224450,224452,224454,224456,224457,224460,224464,224466,224476,224489,224497,224503,224508,224524,224540,224545,224560,224570,224572,224588,224678):
    try:
        L=url(r); f=uproot.open(XF('root://eospublic.cern.ch/'+L[0])); pk=f['PKUP'].arrays(['psTime'],library='np')['psTime']; g=pk[pk>1e17]; T=lambda x:dt.datetime.fromtimestamp(x/1e9,dt.timezone.utc).strftime('%d %H:%M')+' UTC'
        h=''
        for k in f.keys():
            if 'hist' in k.lower(): h=str(f[k])[:200]+' '+str(f[k].all_members)[:400]
        print(r,len(L),L[0][-60:],T(g.min()) if len(g) else '-',T(g.max()) if len(g) else '-',len(pk),h,flush=True)
        if r==224457: print(f.keys())
    except Exception as e: print(r,'ERR',repr(e)[:160],flush=True)
