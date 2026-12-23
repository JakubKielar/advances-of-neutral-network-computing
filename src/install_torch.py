"""Install PyTorch (CPU) if missing and verify the installation."""

import subprocess
import sys

STATUS = r'C:\Users\Kuba\AppData\Local\Temp\cline_torch_install.txt'
lines = []


def log(msg=''):
    lines.append(str(msg))
    print(msg, flush=True)


def main():
    try:
        import torch
        log('torch already installed: %s' % torch.__version__)
    except ImportError:
        log('torch not found -> running: pip install torch ...')
        r = subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--quiet',
             '--progress-bar', 'off', 'torch'],
            capture_output=True, text=True,
        )
        log('pip exit code: %s' % r.returncode)
        if r.stdout:
            log('pip stdout tail: %s' % r.stdout[-400:])
        if r.stderr:
            log('pip stderr tail: %s' % r.stderr[-400:])
        if r.returncode != 0:
            raise SystemExit('pip install failed')
        import torch
        log('torch installed: %s' % torch.__version__)

    import numpy as np
    log('numpy: %s' % np.__version__)
    x = torch.linspace(0.0, 1.0, 6)
    log('smoke test tensor: %s' % [round(v, 3) for v in x.tolist()])
    log('cuda available: %s' % torch.cuda.is_available())

    with open(STATUS, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('WROTE %s' % STATUS)


if __name__ == '__main__':
    main()
