"""Verify fault_detection_split.npz: integrity + reproducibility check.

Loads the split file, prints shapes/label sums, then re-runs
prepare_data.py and compares a SHA-256 hash of the entire content to
prove the split is reproducible with the fixed seed.
"""

import hashlib
import os
import subprocess
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_NPZ = os.path.join(PROJ, 'data', 'fault_detection_split.npz')
PREPARE = os.path.join(PROJ, 'src', 'prepare_data.py')
STATUS = r'C:\Users\Kuba\AppData\Local\Temp\cline_verify_status.txt'

lines = []


def log(msg=''):
    lines.append(str(msg))
    print(msg, flush=True)


def npz_hash(path):
    d = np.load(path)
    h = hashlib.sha256()
    for k in sorted(d.files):
        h.update(k.encode())
        h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest(), {k: tuple(d[k].shape) for k in sorted(d.files)}


def main():
    log('=== verify split npz ===')
    h1, shapes = npz_hash(OUT_NPZ)
    log('hash (run 1): %s' % h1)
    for k in sorted(shapes):
        log('  %-12s shape=%s' % (k, shapes[k]))
    d = np.load(OUT_NPZ)
    log('label sums  : train=%d val=%d test=%d'
        % (int(d['y_train'].sum()), int(d['y_val'].sum()), int(d['y_test'].sum())))
    log('test size   : %d (faults=%d, normals=%d)'
        % (len(d['y_test']), int(d['y_test'].sum()),
           int((d['y_test'] == 0).sum())))
    log('seed stored : %s' % d['seed'])

    log('re-running prepare_data.py ...')
    r = subprocess.run([sys.executable, PREPARE], capture_output=True, text=True)
    log('re-run exit code: %s' % r.returncode)
    h2, _ = npz_hash(OUT_NPZ)
    log('hash (run 2): %s' % h2)
    log('REPRODUCIBLE: %s' % ('YES (identical hash)' if h1 == h2 else 'NO !!!'))

    with open(STATUS, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WROTE %s' % STATUS)


if __name__ == '__main__':
    main()
