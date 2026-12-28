import json,sys,re
P=json.load(open('model/out/parts_all.json'))
for p in P:
    if re.search(sys.argv[1],p['id']): print(p['id'],'|',p['name'][:60],'|',p['material'],round(p.get('kg') or 0,1),'|',p['pos'],p.get('rot') or '',p['shape'],p.get('size') or [p.get(k) for k in('r','r_in','r_out','r1','r2','h') if p.get(k) is not None], str(p.get('poly',''))[:120],'|',p['confidence'],p.get('date_from',''),p.get('date_to',''))
