"""Record format of hall_g4 output (.rec) and helpers to load runs."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

REC = np.dtype([('evt', '<i4'), ('kind', '<i2'), ('id', '<i2'), ('pdg', '<i4'), ('E', '<f4'), ('x', '<f4'), ('y', '<f4'),
                ('z', '<f4'), ('ux', '<f4'), ('uy', '<f4'), ('uz', '<f4'), ('t', '<f4'), ('w', '<f4'), ('L', '<f4'),
                ('cvol', '<i2'), ('cproc', '<i2'), ('fvol', '<i2'), ('src', '<i2'), ('srcE', '<f4'), ('rdisk', '<f4'),
                ('vx', '<f4'), ('vy', '<f4'), ('vz', '<f4'), ('fx', '<f4'), ('fy', '<f4'), ('fz', '<f4'), ('gen', '<i2'),
                ('trk', '<i2')])
SRC = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('ux', '<f4'), ('uy', '<f4'), ('uz', '<f4'),
                ('E', '<f4'), ('t', '<f4'), ('w', '<f4'), ('rdisk', '<f4'), ('type', '<i4'), ('idx', '<i4')])
C_CM_NS = 29.9792458


def load(prefix: str | Path):
    """One job: records and its json (volume and process tables)."""
    prefix = str(prefix)
    j = json.load(open(prefix + '.json'))
    d = np.fromfile(prefix + '.rec', REC)
    return d, j
