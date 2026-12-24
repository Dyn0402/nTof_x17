"""One-off (2026-12-24): put the Paper I suggestions of the *.review.json files on the hub's Writing page as note cards.

Each suggestion becomes a note with a proposed edit (Accept / Change / Reject). A suggestion Dylan had already accepted is
accepted through the page with his own wording, so it is written into the .tex and listed as done. Refuses to run twice.
"""
import json, os, sys, urllib.request
from pathlib import Path
P = Path(__file__).resolve().parent.parent
cfg = json.load(open(os.path.expanduser('~/.claude-hub/config.json')))

def api(method, url, body=None):
    r = urllib.request.Request(f"http://127.0.0.1:{cfg.get('port', 7777)}/api/writing/dylan{url}", method=method,
                               headers={'Authorization': 'Bearer ' + cfg['token'], 'Content-Type': 'application/json'},
                               data=json.dumps(body).encode() if body is not None else None)
    try:
        return json.load(urllib.request.urlopen(r))
    except urllib.error.HTTPError as e:
        sys.exit(f'{url}: {e.code} {e.read().decode()[:600]}')

if api('GET', '/projects/paper-i/notes'):
    sys.exit('Paper I already has notes on the Writing page. Not run again.')

def add(file, text, edits, quote=None, kind='edit'):
    blocks = ''.join(f'\n<<<<<<< {file}\n{o}\n=======\n{n}\n>>>>>>>\n' for o, n in edits)
    n = api('POST', '/projects/paper-i/notes', dict(by='claude', kind=kind, text=text + '\n' + blocks,
            anchor=dict(file=file, line=1, quote=quote or edits[0][0])))
    got = [(e['old'], e['new']) for e in n['thread'][0].get('edits', [])]
    assert got == list(edits), (file, text[:60])
    return n

cross = {s: {h['id']: h for h in json.load(open(P / f'paper2/review/crosspaper/P1_{s}.review.json'))['hunks']}
         for s in ('S03_setup', 'S04_angle')}
accept, count = [], 0
for f in sorted((P / 'paper1_trim').glob('S*.review.json')):
    d = json.load(open(f))
    file = os.path.relpath((f.parent / d['target']).resolve(), P / 'paper1_v5')
    for h in d['hunks']:
        text, edits = f"**Shorter text: {h['title']}.** {h['note']}", [(h['old'], h['new'])]
        if f.name.startswith('S04') and h['id'] == '6':     # Paper II has another proposal for the end of the same passage
            c = cross['S04_angle']['2']
            text = (f"**{h['title']}: two alternatives, accept one and reject the other.**\n\n1. *Shorter text.* {h['note']}\n\n"
                    f"2. *Name the pillars as part of the excess (from the Paper II update).* {c['note']}")
            edits.append((c['old'], c['new']))
        n = add(file, text, edits)
        count += 1
        if h['status'] == 'accepted':
            accept.append((n, h.get('final') or h['new']))
for s, i in (('S03_setup', '1'), ('S04_angle', '1')):
    h = cross[s][i]
    add(f"sections/{s[1:]}.tex", f"**From the Paper II update: {h['title']}.** {h['note']}", [(h['old'], h['new'])])
    count += 1
for n, final in accept:
    r = api('POST', f"/notes/{n['id']}/edits/{n['thread'][0]['edits'][0]['id']}", dict(action='accept', text=final))
    print('accepted', r['id'], r['status'], r['thread'][0]['text'][:70])
print(count, 'cards')
