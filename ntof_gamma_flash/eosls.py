#!/usr/bin/env python
"""eosls.py DIR [DIR ...] -- list EOS directories from the desktop (run with ~/.venvs/xrd/bin/python).

Prints name, size, and 'd' for directories. Uses root://eospublic.cern.ch with the Kerberos ticket (klist).
"""
import sys
from XRootD import client
from XRootD.client.flags import DirListFlags

fs = client.FileSystem('root://eospublic.cern.ch')
for d in sys.argv[1:]:
    st, listing = fs.dirlist(d, DirListFlags.STAT)
    print('==', d, 'ok' if st.ok else st.message)
    if listing:
        for e in sorted(listing, key=lambda e: e.name):
            print(f'{e.statinfo.size:>14d} {"d" if e.statinfo.flags & 2 else "-"} {e.name}')
