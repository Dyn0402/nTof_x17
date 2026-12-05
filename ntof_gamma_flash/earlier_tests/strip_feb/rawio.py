"""rawio.py -- stream n_TOF raw stream1 files of the Feb 2026 MGAS runs from EOS (read-only) with XRootD.

Uses the XRootD bindings of ~/.venvs/xrd (same Python 3.12) and the bank parser ntof_raw.py of
nTof_x17_DAQ/stream1_monitor. Nothing is written to EOS."""
import sys, struct, io, pathlib
sys.path.append(str(pathlib.Path.home() / '.venvs/xrd/lib/python3.12/site-packages'))
sys.path.insert(0, str(pathlib.Path.home() / 'PycharmProjects/nTof_x17_DAQ/stream1_monitor'))
from XRootD import client                      # noqa: E402
from XRootD.client.flags import DirListFlags   # noqa: E402
from ntof_raw import iter_banks, parse_acqc, parse_eveh  # noqa: E402

URL = 'root://eospublic.cern.ch/'
RAWDIR = '/eos/experiment/ntof/DAQ/2026/EAR2/BeamCommissioning/{run}/stream1'


def list_files(run):
    fs = client.FileSystem(URL)
    st, ls = fs.dirlist(RAWDIR.format(run=run), DirListFlags.STAT)
    names = [e.name for e in ls if e.name.endswith('.raw.finished')]
    return sorted(names, key=lambda n: int(n.split('_')[1]))


def read_bytes(run, name, nbytes=None):
    f = client.File()
    st, _ = f.open(URL + RAWDIR.format(run=run) + '/' + name)
    if not st.ok:
        raise IOError(st.message)
    st, info = f.stat()
    size = info.size if nbytes is None else min(nbytes, info.size)
    chunks, off, step = [], 0, 64 << 20
    while off < size:
        st, d = f.read(off, min(step, size - off))
        if not st.ok:
            raise IOError(st.message)
        chunks.append(d); off += len(d)
        if not d:
            break
    f.close()
    return b''.join(chunks)


def eveh_time_ns(payload):
    """EVEH words 6-7 hold the bunch time as a float64 in ns since the epoch (UTC)."""
    return struct.unpack_from('<d', payload, 24)[0]


def addh_user(payload):
    """ADDH carries the lsaCycle user string, e.g. TOF_26 (dedicated) or EAST_T9_26 (parasitic)."""
    i = payload.find(b'user')
    j = payload.rfind(b'\x00', 0, i)
    s = payload[64:i].replace(b'\x00', b' ').split()
    return s[-1].decode('ascii', 'replace') if s else ''


def iter_events_bytes(buf):
    """Yield dict(event, t_ns, user, channels={(det,chan): blocks}) from an in-memory raw file."""
    cur = None
    for off, tag, ver, pay in iter_banks(io.BytesIO(buf)):
        if tag == 'EVEH':
            if cur is not None:
                yield cur
            e = parse_eveh(pay)
            cur = dict(event=e['event'], t_ns=eveh_time_ns(pay), user='', channels={})
        elif tag == 'ADDH' and cur is not None:
            cur['user'] = addh_user(pay)
        elif tag == 'ACQC' and cur is not None:
            det, chan, blocks = parse_acqc(pay)
            cur['channels'][(det.strip(' \x00'), chan)] = blocks
    if cur is not None:
        yield cur
