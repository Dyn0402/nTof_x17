"""getex.py -- EXFOR point tables (github arjankoning1/exfortables) for C and O channels -> xs/exfor/"""
import json,urllib.request as u,os,sys
R='https://api.github.com/repos/arjankoning1/exfortables/contents/'
def ls(p):
    try: return json.load(u.urlopen(R+p,timeout=30))
    except Exception as e: print(p,e); return []
o=os.path.dirname(os.path.abspath(__file__))+'/xs/exfor/'
for p in sys.argv[1:]:
    d=ls(p); print(p,[(x['name'],x['type']) for x in d][:60])
    for x in d:
        if x['type']=='file' and x['size']<4e5: open(o+p.replace('/','_')+'__'+x['name'],'wb').write(u.urlopen(x['download_url'],timeout=30).read())
