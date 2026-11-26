"""Repeat the real import order in fresh processes without opening a camera."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PROBE = '''import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(90, exit=True)
import sys
print(sys.version, flush=True)
import run_portable
from inference_device import DEVICE
print('Torch/device OK:', DEVICE, flush=True)
from estimater import FoundationPose
print('Pose libraries OK', flush=True)
import trimesh
import numpy as np
mesh = run_portable.load_object_mesh('../SR300_step_target_M4.stl', .001, [255,255,255])
_, extents = trimesh.bounds.oriented_bounds(mesh)
np.testing.assert_allclose(np.sort(extents), [.038,.14,.18], atol=1e-6)
print('trimesh/STL OK', extents, flush=True)
faulthandler.cancel_dump_traceback_later()
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    out = args.output or ROOT / 'debug' / f'startup-check-{time.time_ns()}'
    out.mkdir(parents=True, exist_ok=False)
    print(f'Checking {args.trials} independent starts; logs: {out}', flush=True)
    results = []
    for index in range(args.trials):
        log = out / f'trial-{index+1:02d}.log'
        start = time.perf_counter()
        with log.open('w', encoding='utf-8') as stream:
            try:
                result = subprocess.run([sys.executable, '-u', '-X', 'faulthandler', '-c', PROBE],
                                        cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=110)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
        results.append(dict(trial=index+1, exit=code, seconds=round(time.perf_counter()-start, 2), log=str(log)))
        (out / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        print(f'{index+1}/{args.trials}: exit={code}; {results[-1]["seconds"]}s', flush=True)
        if code != 0:
            print(log.read_text(encoding='utf-8', errors='replace')[-6000:], flush=True)
            return 1
    print('All independent starts passed. This does not prove long-term system stability.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
