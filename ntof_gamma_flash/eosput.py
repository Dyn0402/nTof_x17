#!/usr/bin/env python3
"""Copy local files to EOS from the desktop through XRootD (Kerberos), with an adler32 check.

    ~/.venvs/xrd/bin/python ntof_gamma_flash/eosput.py LOCAL_DIR /eos/.../DEST_DIR

Copies every file under LOCAL_DIR (recursively) to DEST_DIR, creating directories.
"""
import os
import sys
from XRootD import client
from XRootD.client.flags import MkDirFlags

HOST = 'root://eospublic.cern.ch'


def main():
    src, dst = sys.argv[1].rstrip('/'), sys.argv[2].rstrip('/')
    fs = client.FileSystem(HOST)
    cp = client.CopyProcess()
    n = 0
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        d = dst if rel == '.' else f'{dst}/{rel}'
        st, _ = fs.mkdir(d, MkDirFlags.MAKEPATH)
        if not st.ok and 'exist' not in st.message.lower():
            print('mkdir failed', d, st.message); return 1
        for f in files:
            cp.add_job(os.path.join(root, f), f'{HOST}/{d}/{f}', force=True, checksummode='end2end', checksumtype='adler32')
            n += 1
    cp.prepare()
    st, results = cp.run()
    bad = [r for r in results if not r['status'].ok]
    print(f'{n - len(bad)}/{n} files copied to {dst}')
    for r in bad:
        print('FAILED', r['status'].message)
    return 1 if (bad or not st.ok) else 0


if __name__ == '__main__':
    raise SystemExit(main())
