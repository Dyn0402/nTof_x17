"""Convert the hall model's station phase space (npy + json) to the text format
read by MX17_Full_Geant --flash-ps (one line per record):
    pdg  T[MeV]  x y h [cm]  ux uy uz  t[ns]  w  cc fc cproc src ib
ib = 1 for an uncollided in-beam source particle: entry radius < 4 cm and
first-interaction class "none: in-beam, no interaction".
Records are shuffled with a fixed seed so any contiguous range (one process)
is a fair sample; the permutation is saved next to the output (order.npy).
"""
import argparse
import json
from pathlib import Path

import numpy as np

SRC = Path('/media/ucla/work/nTof_x17/gamma_flash/out/hall_g4/station_phase_space_ours_shielding.npy')
OUT = Path('/media/ucla/work/nTof_x17/gamma_flash/g4/hall_ps')
R_INBEAM_CM = 4.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', type=Path, default=SRC)
    ap.add_argument('--out', type=Path, default=OUT)
    a = ap.parse_args()
    d = np.load(a.src)
    meta = json.load(open(a.src.with_suffix('.json')))
    fc_none = meta['first_int_classes'].index('none: in-beam, no interaction')
    order = np.random.default_rng(20261203).permutation(len(d))
    d = d[order]
    r = np.hypot(d['x_cm'], d['y_cm'])
    ib = ((r < R_INBEAM_CM) & (d['first_int_class'] == fc_none)).astype(int)
    a.out.mkdir(parents=True, exist_ok=True)
    txt = a.out / 'station_ps.txt'
    cols = np.column_stack([d['pdg'], d['E_MeV'], d['x_cm'], d['y_cm'], d['h_cm'], d['ux'], d['uy'], d['uz'],
                            d['t_ns'], d['w_per_pulse'], d['creation_class'], d['first_int_class'],
                            d['creator_process'], d['src_type'], ib])
    fmt = ['%d', '%.7g', '%.6g', '%.6g', '%.6g', '%.8g', '%.8g', '%.8g', '%.7g', '%.10g', '%d', '%d', '%d', '%d', '%d']
    np.savetxt(txt, cols, fmt=fmt, header='pdg T_MeV x_cm y_cm h_cm ux uy uz t_ns w cc fc cproc src ib')
    np.save(a.out / 'order.npy', order)
    meta = dict(meta, converted=str(txt), n=len(d), shuffle_seed=20261203, inbeam_def=f'r < {R_INBEAM_CM} cm and '
                'first_int_class == none', inbeam_records=int(ib.sum()),
                inbeam_weight=float(d['w_per_pulse'][ib == 1].sum()), total_weight=float(d['w_per_pulse'].sum()))
    json.dump(meta, open(a.out / 'station_ps_meta.json', 'w'), indent=1)
    print(txt, len(d), 'in-beam records', ib.sum())


if __name__ == '__main__':
    main()
