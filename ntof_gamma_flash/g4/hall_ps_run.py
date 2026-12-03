"""Run the hall phase space through MX17_Full_Geant (--flash-ps): two target
configurations (none, capsule), gas ArIso9010, the shuffled record file split
into NCHUNK contiguous ranges, each range cycled LOOPS times (random azimuth
per use).  Outputs: /media/ucla/work/nTof_x17/gamma_flash/g4/hall_ps/<cfg>/."""
import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BIN = Path.home() / 'CLionProjects/MX17_Full_Geant_gflash/build-gflash/mx17_full_sim'
WORK = Path('/media/ucla/work/nTof_x17/gamma_flash/g4/hall_ps')
PS = WORK / 'station_ps.txt'
N = 447081
GAS = 'ArIso9010'
ENV = dict(os.environ, LD_LIBRARY_PATH=f"{Path.home()}/Software/geant4-11.4.3/lib:{Path.home()}/Software/root_6_40/lib")


def job(cfg, k, nchunk, loops):
    a, b = k * N // nchunk, (k + 1) * N // nchunk
    d = WORK / cfg
    d.mkdir(parents=True, exist_ok=True)
    out = d / f'{cfg}_c{k:02d}'
    if Path(str(out) + '_t0.root').exists():
        return cfg, k, 0.0, 'skip'
    cmd = [str(BIN), '-n', str((b - a) * loops), '-t', '1', '-s', str(1000 + 37 * k + (0 if cfg == 'none' else 500)),
           '-g', GAS, '-o', str(out), '--flash-ps', str(PS), '--flash-ps-range', str(a), str(b)]
    if cfg == 'none':
        cmd += ['--target', 'none']
    t0 = time.time()
    with open(str(out) + '.log', 'w') as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=ENV, cwd=d).returncode
    return cfg, k, time.time() - t0, 'ok' if rc == 0 else f'FAIL rc={rc}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=10)
    ap.add_argument('--nchunk', type=int, default=10)
    ap.add_argument('--loops', type=int, default=40)
    ap.add_argument('--cfgs', default='none,capsule')
    a = ap.parse_args()
    jobs = [(c, k) for c in a.cfgs.split(',') for k in range(a.nchunk)]
    with ThreadPoolExecutor(a.procs) as ex:
        for r in ex.map(lambda j: job(j[0], j[1], a.nchunk, a.loops), jobs):
            print(*r, flush=True)


if __name__ == '__main__':
    main()
