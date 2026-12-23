"""Download the public 'Electrical Fault Detection' dataset into project/data/.

Attempts (in order):
  1. kagglehub (anonymous download of public Kaggle datasets) - slug
     'esathyaprakash/electrical-fault-detection' (dataset author's page).
  2. Direct Kaggle API endpoint (anonymous).
  3. Raw GitHub mirror from the dataset author's repository
     (sathyaprakash000/Electrical-Fault-detection-and-classification):
     classData.csv is copied as-is, detect_dataset.xlsx is converted to CSV.

Logs everything to a status file so progress can be verified.
"""

import io
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ, 'data')
RESULTS_DIR = os.path.join(PROJ, 'results')
STATUS = r'C:\Users\Kuba\AppData\Local\Temp\cline_dl2_status.txt'
TARGET = os.path.join(DATA_DIR, 'detect_dataset.csv')
TARGET_CLASS = os.path.join(DATA_DIR, 'classData.csv')

KAGGLE_SLUGS = [
    'esathyaprakash/electrical-fault-detection',
    'esathyaprakash/electrical-fault-detection-and-classification',
]
GH_BASE = ('https://raw.githubusercontent.com/sathyaprakash000/'
           'Electrical-Fault-detection-and-classification/main/')

lines = []


def log(msg):
    lines.append(str(msg))
    print(msg, flush=True)


def ensure_pkg(name):
    try:
        __import__(name)
        return True
    except ImportError:
        log('installing %s ...' % name)
        r = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--quiet', name],
            capture_output=True, text=True,
        )
        log('pip install %s -> rc=%s' % (name, r.returncode))
        if r.returncode != 0:
            log('pip stderr tail: %s' % r.stderr[-500:])
            return False
        try:
            __import__(name)
            return True
        except ImportError:
            return False


def try_kagglehub():
    log('--- method: kagglehub ---')
    if not ensure_pkg('kagglehub'):
        return False
    import kagglehub
    for slug in KAGGLE_SLUGS:
        log('slug: %s' % slug)
        try:
            path = kagglehub.dataset_download(slug)
            log('  returned: %s' % path)
            found = []
            if os.path.isdir(path):
                for dirpath, _dirnames, filenames in os.walk(path):
                    for fn in filenames:
                        found.append(os.path.join(dirpath, fn))
            elif os.path.isfile(path):
                found = [path]
            got_detect = False
            for f in found:
                base = os.path.basename(f).lower()
                if base == 'detect_dataset.csv':
                    shutil.copy2(f, TARGET)
                    log('  copied detect_dataset.csv (%d bytes)' % os.path.getsize(TARGET))
                    got_detect = True
                elif base == 'classdata.csv':
                    shutil.copy2(f, TARGET_CLASS)
                    log('  copied classData.csv (%d bytes)' % os.path.getsize(TARGET_CLASS))
            if got_detect:
                return True
            log('  downloaded files: %s' % found)
        except Exception as e:  # noqa: BLE001
            log('  error: %r' % e)
    return False


def try_direct_kaggle():
    import urllib.request
    log('--- method: direct Kaggle API ---')
    for slug in KAGGLE_SLUGS:
        url = 'https://www.kaggle.com/api/v1/datasets/download/%s' % slug
        log('url: %s' % url)
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            log('  downloaded %d bytes' % len(data))
            zf = zipfile.ZipFile(io.BytesIO(data))
            log('  archive contents: %s' % zf.namelist())
            got_detect = False
            for name in zf.namelist():
                base = os.path.basename(name).lower()
                if base == 'detect_dataset.csv':
                    with open(TARGET, 'wb') as fh:
                        fh.write(zf.read(name))
                    log('  extracted detect_dataset.csv')
                    got_detect = True
                elif base == 'classdata.csv':
                    with open(TARGET_CLASS, 'wb') as fh:
                        fh.write(zf.read(name))
                    log('  extracted classData.csv')
            if got_detect:
                return True
        except Exception as e:  # noqa: BLE001
            log('  error: %r' % e)
    return False


def try_github():
    import urllib.request
    log('--- method: GitHub mirror (dataset author repo) ---')

    def fetch(url, timeout=300):
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    try:
        data = fetch(GH_BASE + 'classData.csv')
        with open(TARGET_CLASS, 'wb') as f:
            f.write(data)
        log('classData.csv: %d bytes' % len(data))
    except Exception as e:  # noqa: BLE001
        log('classData.csv error: %r' % e)

    try:
        xbytes = fetch(GH_BASE + 'detect_dataset.xlsx')
        log('detect_dataset.xlsx: %d bytes' % len(xbytes))
        tmp = os.path.join(tempfile.gettempdir(), 'detect_dataset_dl.xlsx')
        with open(tmp, 'wb') as f:
            f.write(xbytes)
        if not ensure_pkg('openpyxl'):
            log('cannot convert xlsx without openpyxl')
            return False
        import pandas as pd
        df = pd.read_excel(tmp)
        log('xlsx parsed, shape: %r, columns: %r' % (df.shape, list(df.columns)))
        df.to_csv(TARGET, index=False)
        log('wrote %s (%d bytes)' % (TARGET, os.path.getsize(TARGET)))
        return True
    except Exception as e:  # noqa: BLE001
        log('detect_dataset error: %r' % e)
        return False


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    ok = try_kagglehub()
    source = 'kagglehub'
    if not ok:
        ok = try_direct_kaggle()
        source = 'kaggle-direct'
    if not ok:
        ok = try_github()
        source = 'github (author repo, xlsx converted to csv)'

    log('')
    log('FINAL RESULT: %s via %s' % ('SUCCESS' if ok else 'FAILED', source))
    if ok and os.path.isfile(TARGET):
        log('detect_dataset.csv size on disk: %d bytes' % os.path.getsize(TARGET))
        with open(TARGET, 'r', encoding='utf-8', errors='replace') as f:
            head = f.read(600)
        log('HEAD (first 600 chars):')
        log(head)

    with open(STATUS, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WROTE %s' % STATUS)


if __name__ == '__main__':
    main()
