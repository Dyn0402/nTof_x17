"""Which strips a multiplexing card joins. For every Mec8 net of the M2 or M4 card (out/<card>_pogo_to_mec8.json,
from card_trace.py), take its pogo pads, give each pad the strip it carries (the M1 card is a one-to-one card:
rerun/pogo_check/layout.py gives pad -> M1 channel, mx17_m1_map.csv gives channel -> strip position), and list the
strip numbers that end up on one channel. Strips are numbered by position / 0.78 mm within one card (256 strips).
"""
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'rerun/pogo_check'))
import layout                                  # noqa: E402

pos, gnd, nc = layout.card_layout()            # M1 local channel 0..255 -> (col, row)
pad2ch = {v: k for k, v in pos.items()}
smap = {}
for r in csv.DictReader(open(REPO / 'mx17_m1_map.csv')):
    if r['axis'] == 'x':
        smap[(int(r['connector']), int(r['channel']))] = float(r['x_position_mm'])


def strip_of_channel(ch):                      # card 0 = FEU channels 0..255 of the x view
    return int(round(smap[(ch // 64 + 1, ch % 64)] / 0.78))


def main(card):
    pogo = json.load(open(HERE / 'out' / f'{card}_pogo_to_mec8.json'))
    nets = collections.defaultdict(list)
    for o in pogo:
        if len(o['mec']) != 1:
            continue
        cr = (int(round(o['x'] - 228.5)), int(round(o['y'] - 85.34)))
        if cr in pad2ch:
            nets[o['net']].append(strip_of_channel(pad2ch[cr]))
    groups = sorted(sorted(v) for v in nets.values())
    span = collections.Counter(tuple(np.diff(g)) for g in groups)
    print(f'{card}: {len(groups)} channels; strips per channel',
          dict(collections.Counter(len(g) for g in groups)))
    print('  most common spacing patterns (differences between the joined strips):', span.most_common(6))
    print('  first groups:', groups[:6])
    json.dump(groups, open(HERE / 'out' / f'{card}_strip_groups.json', 'w'))
    return groups


if __name__ == '__main__':
    for c in sys.argv[1:] or ['M2', 'M4']:
        main(c)
