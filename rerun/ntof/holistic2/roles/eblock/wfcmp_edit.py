s=open('wfcmp.py').read()
i=s.index("def lcd("); j=s.index("if __name__")
s=s[:i]+s[j:]
s=s.replace("from rerun.ntof.ringing import live_cm as L, deflect as DF","sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/eblock/code')\nfrom rerun.ntof.ringing import live_cm as L, deflect as DF\nassert hasattr(L,'AC'),L.__file__")
s=s.replace("ref=L.Ref(np.stack([x.reshape(-1,512) for x in a if len(x)==r.n_sample*512]).astype(np.float32))","a=np.stack([x.reshape(-1,512) for x in a if len(x)==r.n_sample*512]).astype(np.float32); L.AC=False; ref=L.Ref(a); L.AC=True; rac=L.Ref(a); print(p,'nfull',ref.nfull,rac.nfull,'templates',len(ref.tmpl),len(rac.tmpl),'noise',np.median(ref.noise).round(1),np.median(rac.noise).round(1),'pass2',np.median(r.noise).round(1))")
s=s.replace("lambda x:lcd(ref,x),ref.noise","lambda x:ac(rac,x),rac.noise").replace("    O=[]\n","    O=[]\n    def ac(q,x):\n        L.AC=True\n        try: return q.correct(x)\n        finally: L.AC=False\n",1)
s=s.replace("b0=ref.correct(raw)[1]; o['blocked']=b0.mean()","bl=ref.correct(raw)[1]; b0=ac(rac,raw)[1]; o['blocked']=b0.mean(); o['blocked_live']=bl.mean()").replace("w,_=ref.correct(raw.T); c0","w,_=ac(rac,raw.T); c0").replace("w>2*ref.noise","w>2*rac.noise")
s=s.replace("h=t[(t.ms>1)&(t.ms<16)]","h=t[((t.ms>1)&(t.ms<16))|((t.ms>40)&(t.ms<50))]").replace("[2,3,4,5,6,8,10,12]","[2,3,4,5,6,8,10,12,16]").replace("12,16])]","12,16,60])").replace("[1,2,3,4,6,8,12,16]","[1,2,3,4,6,8,12,16,60]").replace("blocked=('blocked','mean'),","blocked=('blocked','mean'),blocked_live=('blocked_live','mean'),")
open('wfcmp.py','w').write(s)
