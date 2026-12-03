#!/usr/bin/env python
"""eosget.py SRC DST [SRC DST ...] -- copy files from EOS to local disk with an adler32 check.

Run with ~/.venvs/xrd/bin/python (the venv that has the XRootD bindings; it has no numpy).
SRC is an /eos/... path, read through root://eospublic.cern.ch with the Kerberos ticket.
Exits 1 if any copy fails.
"""
import os
import sys
from XRootD import client

args = sys.argv[1:]
cp = client.CopyProcess()
for src, dst in zip(args[0::2], args[1::2]):
    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    cp.add_job('root://eospublic.cern.ch/' + src, dst, checksummode='end2end', checksumtype='adler32', force=True)
cp.prepare()
st, res = cp.run()
bad = [r for r in res if not r['status'].ok]
print('copied', len(res) - len(bad), 'failed', len(bad))
for r in bad[:10]:
    print('  ', r['status'].message)
sys.exit(1 if bad else 0)
