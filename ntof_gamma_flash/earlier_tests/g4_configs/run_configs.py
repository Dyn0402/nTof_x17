"""Run the configurations of configs.py through MX17_Full_Geant (--flash-ps).

Each configuration: the shuffled hall record file (../../g4/hall_ps_convert.py) split into NCHUNK
contiguous ranges, each record used LOOPS times (random azimuth per use).  The same seed is used
for chunk k in every configuration.  When the last chunk of a configuration finishes, it is
reduced (reduce_config.py) and its ROOT files are deleted.

Outputs: $WORK_DATA/nTof_x17/gamma_flash/earlier/g4_configs/runs/<name>/ (logs, reduced tables).
Usage: run_configs.py [--procs 12] [--only name,name] [--loops 40]
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from configs import CONFIGS, args  # noqa: E402

BIN = Path.home() / 'CLionProjects/MX17_Full_Geant_gflash/build-cfg/mx17_full_sim'
WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash/earlier/g4_configs/runs'
PS = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash/g4/hall_ps/station_ps.txt'
N = 447081
ENV = dict(os.environ, LD_LIBRARY_PATH=f"{Path.home()}/Software/geant4-11.4.3/lib:{Path.home()}/Software/root_6_40/lib")
PY = '/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python'


def job(name, k, nchunk, loops):
    a, b = k * N // nchunk, (k + 1) * N // nchunk
    d = WORK / name
    d.mkdir(parents=True, exist_ok=True)
    out = d / f'c{k:02d}'
    if Path(str(out) + '_t0.root').exists() or (d / 'reduced.parquet').exists():
        return 0.0, 'skip'
    cmd = [str(BIN), '-n', str((b - a) * loops), '-t', '1', '-s', str(7000 + 37 * k), '-o', str(out),
           '--flash-ps', str(PS), '--flash-ps-range', str(a), str(b)] + args(name)
    t0 = time.time()
    with open(str(out) + '.log', 'w') as log:
        log.write(' '.join(cmd) + '\n')
        log.flush()
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=ENV, cwd=d).returncode
    return time.time() - t0, 'ok' if rc == 0 else f'FAIL rc={rc}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--nchunk', type=int, default=10)
    ap.add_argument('--loops', type=int, default=40)
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    names = [n for n in CONFIGS if not a.only or n in a.only.split(',')]
    left = {n: a.nchunk for n in names}
    fails = {n: 0 for n in names}
    lock = threading.Lock()

    def run(nk):
        n, k = nk
        dt, st = job(n, k, a.nchunk, a.loops)
        with lock:
            left[n] -= 1
            fails[n] += st.startswith('FAIL')
            done = left[n] == 0
            print(f'{time.strftime("%H:%M:%S")} {n} c{k:02d} {dt:7.0f} s {st}', flush=True)
        if done and fails[n] == 0 and not (WORK / n / 'reduced.parquet').exists():
            rc = subprocess.run([PY, str(HERE / 'reduce_config.py'), n, '--delete'],
                                capture_output=True, text=True)
            print(f'{time.strftime("%H:%M:%S")} {n} reduced rc={rc.returncode} {rc.stdout.strip()[-200:]} '
                  f'{rc.stderr.strip()[-400:]}', flush=True)

    jobs = [(n, k) for n in names for k in range(a.nchunk)]
    with ThreadPoolExecutor(a.procs) as ex:
        list(ex.map(run, jobs))


if __name__ == '__main__':
    main()
