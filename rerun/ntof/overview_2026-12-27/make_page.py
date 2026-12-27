"""make_page.py [OUT] -- the overview page of 20-27 December 2026: template.html + data/*.json (export_data.py) + data/displays.png (export_displays.py) + data/room.jpg -> one self-contained HTML file"""
import base64, glob, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else H + '/ntof-week-december-2026.html'
b = lambda f, t: f'data:image/{t};base64,' + base64.b64encode(open(f'{H}/data/{f}', 'rb').read()).decode()
D = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(H + '/data/*.json'))}
# public page: the 12B yield is not published while its cause is open (Dylan, 2026-12-27; HANDOFF.md)
D['pulls'] = [q for q in D['pulls'] if not q['q'].startswith('12B decays in the capsule, predicted')]; assert len(D['pulls']) == 37
t = open(H + '/template.html').read()
for k, v in {'@@DISPLAYS@@': b('displays.png', 'png'), '@@ROOM@@': b('room.jpg', 'jpeg'), '/*DATA*/null': json.dumps(D, separators=(',', ':'), ensure_ascii=False)}.items():
    assert t.count(k) == 1, k; t = t.replace(k, v)
open(OUT, 'w').write(t); print(OUT, len(t) // 1024, 'kB')
