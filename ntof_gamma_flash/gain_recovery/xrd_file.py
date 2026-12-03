"""xrd_file.py -- a seekable read-only file object over XRootD, so uproot can read one tree of an EOS ROOT file.

The main venv has no XRootD bindings; the ones in ~/.venvs/xrd (python 3.12, same as .venv) are put on sys.path
at import.  Only the bytes uproot asks for are fetched, so the small `bunches` tree of a 95 MB slim costs ~1 MB.

    import xrd_file; f = xrd_file.open_root('/eos/experiment/ntof/data/x17/july_beam/runs/..../x.root')
"""
import io
import os
import sys

_SP = os.path.expanduser('~/.venvs/xrd/lib/python3.12/site-packages')
if _SP not in sys.path:
    sys.path.append(_SP)
from XRootD import client  # noqa: E402
from XRootD.client.flags import OpenFlags  # noqa: E402


class XrdFile(io.RawIOBase):
    def __init__(self, path, host='root://eospublic.cern.ch/'):
        self.f = client.File()
        st, _ = self.f.open(host + path, OpenFlags.READ)
        if not st.ok:
            raise IOError(st.message)
        st, info = self.f.stat()
        self.size = info.size
        self.pos = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        st, data = self.f.read(self.pos, n)
        if not st.ok:
            raise IOError(st.message)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

    def close(self):
        try: self.f.close()
        finally: super().close()


def open_root(path):
    import uproot
    return uproot.open(XrdFile(path))
