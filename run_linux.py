#!/usr/bin/env python3
"""Linux entry point for the Gen3 + FoundationPose demo (mirrors run_gen3.ps1).

Two isolated environments are used, because the control stack (Kortex SDK,
GStreamer bindings, OpenCV) and the CUDA inference stack (PyTorch,
nvdiffrast) have different requirements:

    .venv-control/bin/python   control, camera and preview processes
    .venv/bin/python           FoundationPose inference on the GPU

Usage: python3 run_linux.py <mode> [arguments...]

No mode sends robot motion without --execute, exactly as on Windows.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
CONTROL_PY = ROOT / '.venv-control' / 'bin' / 'python'
POSE_PY = ROOT / '.venv' / 'bin' / 'python'
GEN3 = ROOT / 'gen3'
STL = ROOT / 'SR300_step_target_M4.stl'
MIRROR = os.environ.get('FOUNDATIONPOSE_PIP_MIRROR', 'https://mirrors.aliyun.com/pypi/simple')

CONTROL_MODES = {'read-state': 'read_state.py', 'rgbd': 'rgbd.py', 'camera': 'camera.py',
                 'depth': 'depth.py', 'preview': 'follow_preview.py',
                 'follow-demo': 'follow_demo.py', 'motion-test': 'motion_test.py'}

HELP = """Gen3 + FoundationPose demo (Linux / DGX Spark)
  check                            Offline checks: GStreamer depth, demo and preview imports
  gpu-check                        Offline CUDA check: rasterizer, depth filter, refiner, scorer
  test                             Offline Gen3 regression suite
  read-state                       Read device status and camera calibration
  rgbd                             RGB-D input preview (RRTP colour + depth)
  camera                           Colour RTSP preview only
  depth                            Depth RTSP preview only
  preview                          Read-only target preview: T reference, R reset, Q exit
  follow-demo [--follow-mode pose] Terminal A: teach T, enable G, pause P, quit Q
  motion-test                      Supervised single-axis trial (read only unless --execute)
  pose [--publish-pose]            Terminal B: RGB-D server plus pose publication
  demo [args]                      Run FoundationPose directly with the pose environment
  setup-control                    Create .venv-control and install Kortex/camera deps
  setup-camera / setup-follow      Install those control dependencies only
  setup-depth                      Verify GStreamer; prints the apt packages when missing
See docs/handoff/RUNBOOK.md, NETWORK.md and DGX_SPARK.md.
No command without --execute enables robot motion. Run read-state before pose.
"""


def fail(message):
    print(f'ERROR: {message}', file=sys.stderr)
    return 2


def require(path, hint):
    if not Path(path).exists():
        raise SystemExit(fail(f'{path} is missing. Run: {hint}'))
    return Path(path)


def pose_environment():
    """Environment for the CUDA inference process."""
    environment = dict(os.environ)
    cuda_home = environment.get('CUDA_HOME', '/usr/local/cuda')
    environment['CUDA_HOME'] = cuda_home
    environment['PATH'] = f'{cuda_home}/bin:' + environment.get('PATH', '')
    environment['MPLBACKEND'] = 'Agg'
    environment['PYTHONUNBUFFERED'] = '1'
    environment.setdefault('FOUNDATIONPOSE_DEVICE', 'cuda')
    environment.setdefault('FOUNDATIONPOSE_BATCH_SIZE', '8')
    environment.setdefault('FOUNDATIONPOSE_RENDER_BATCH_SIZE', '32')
    return environment


def run(python, script, arguments, environment=None):
    command = [str(python), '-u', str(script)] + [str(a) for a in arguments]
    print('+ ' + ' '.join(command), flush=True)
    return subprocess.call(command, cwd=str(ROOT), env=environment or os.environ.copy())


def run_teeing(python, script, arguments, environment, log_path):
    """Run a child, echo its output and keep a copy for later diagnosis."""
    command = [str(python), '-u', str(script)] + [str(a) for a in arguments]
    print('+ ' + ' '.join(command), flush=True)
    print(f'Inference log: {log_path}', flush=True)
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=str(ROOT), env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        try:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
            return process.wait()
        except KeyboardInterrupt:
            process.send_signal(signal.SIGINT)
            try:
                return process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                return 130
        finally:
            if process.poll() is None:
                process.kill()


def pip_install(arguments):
    command = [str(CONTROL_PY), '-m', 'pip', 'install', '--no-input',
               '-i', MIRROR, '--trusted-host', MIRROR.split('//')[-1].split('/')[0]] + arguments
    print('+ ' + ' '.join(command), flush=True)
    return subprocess.call(command, cwd=str(ROOT))


def setup_control():
    """Create the control environment with the system PyGObject/GStreamer visible."""
    if not Path(CONTROL_PY).exists():
        print(f'Creating {CONTROL_PY.parent.parent} (system site packages for gi/Gst)...', flush=True)
        code = subprocess.call([sys.executable, '-m', 'venv', '--system-site-packages',
                                str(CONTROL_PY.parent.parent)], cwd=str(ROOT))
        if code:
            return code
    for requirement in ('requirements.txt', 'requirements-camera.txt', 'requirements-follow.txt'):
        code = pip_install(['-r', str(GEN3 / requirement)])
        if code:
            return code
    return 0


def setup_depth():
    """Verify the GStreamer stack; the Windows wheels are not used on Linux."""
    code = run(require(CONTROL_PY, 'python3 run_linux.py setup-control'), GEN3 / 'depth.py', ['--check'])
    if code:
        print('\nInstall the GStreamer bindings and plugins with:\n'
              '  sudo apt install -y python3-gi gir1.2-gstreamer-1.0 \\\n'
              '      gir1.2-gst-plugins-base-1.0 gstreamer1.0-plugins-base \\\n'
              '      gstreamer1.0-plugins-good gstreamer1.0-libav\n', flush=True)
    return code


def check_offline():
    control = require(CONTROL_PY, 'python3 run_linux.py setup-control')
    pose = require(POSE_PY, 'bash upstream/setup_spark.sh')
    results = []
    results.append(('depth', run(control, GEN3 / 'depth.py', ['--check'])))
    results.append(('follow-demo', run(control, GEN3 / 'follow_demo.py', ['--check'])))
    results.append(('follow-preview', run(control, GEN3 / 'follow_preview.py', ['--check'])))
    results.append(('gpu', run(pose, ROOT / 'upstream' / 'check_gpu.py',
                               ['--device', 'cuda', '--smoke-test'], pose_environment())))
    print()
    for name, code in results:
        print(f'  {name:14} {"PASS" if code == 0 else "FAIL"}')
    return max(code for _, code in results)


def display_works(python):
    """True when cv2 can actually open a window with the current display."""
    probe = [str(python), '-c', 'import cv2; cv2.namedWindow("probe"); cv2.destroyAllWindows()']
    try:
        result = subprocess.run(probe, cwd=str(ROOT), env=pose_environment(),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25)
        return result.returncode == 0
    except Exception:
        return False


def pose(arguments):
    """Start the RGB-D server (control env) and the pose process (pose env)."""
    control = require(CONTROL_PY, 'python3 run_linux.py setup-control')
    pose_python = require(POSE_PY, 'bash upstream/setup_spark.sh')
    if not any((ROOT / 'upstream' / 'debug').glob('gen3-state-*/report.json')):
        return fail('No read-state report found. Depth needs the camera calibration and '
                    'depth unit from it, so run this first: python3 run_linux.py read-state')
    # Object selection always opens a cv2 window, and OpenCV's Qt backend aborts
    # the whole process when the display is unusable, so check first.
    if not os.environ.get('DISPLAY'):
        return fail('No DISPLAY: the object-selection window cannot open. On the Spark desktop run\n'
                    '  export DISPLAY=:0\n'
                    '  export XAUTHORITY=$HOME/.Xauthority\n'
                    'then start this again (an SSH session without X forwarding has no display).')
    if not display_works(pose_python):
        return fail('DISPLAY is set but cv2 cannot open a window, so object selection would abort '
                    'the pose process. Check XAUTHORITY, or drop a broken X11 forward and use the '
                    "Spark's own display (:0).")
    stamp = int(time.time() * 1000)
    run_dir = ROOT / 'upstream' / 'debug' / f'gen3-pose-{stamp}'
    input_dir = run_dir / 'input'
    pose_dir = run_dir / 'pose'
    # rgbd.py creates its own output directory and requires it not to exist yet,
    # so create only the run folder and let the child make input/.
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f'Pose run: {run_dir}', flush=True)

    # Keep the camera server's output: a silent exit would otherwise leave no clue.
    input_log = (run_dir / 'input.log').open('w', encoding='utf-8')
    print(f'Camera log: {input_log.name}', flush=True)
    server = subprocess.Popen(
        [str(control), '-u', str(GEN3 / 'rgbd.py'), '--serve', '--port', '0',
         '--no-preview', '--seconds', '0', '--output', str(input_dir)],
        cwd=str(ROOT), env=os.environ.copy(), stdout=input_log, stderr=subprocess.STDOUT)
    ready_path = input_dir / 'ready.json'
    deadline = time.monotonic() + 60
    ready = None
    url = None
    try:
        while ready is None:
            if server.poll() is not None:
                return fail('RGB-D input exited before becoming ready; see the run folder.')
            if time.monotonic() > deadline:
                return fail('Timed out waiting for the RGB-D server to become ready.')
            if ready_path.exists():
                try:
                    ready = json.loads(ready_path.read_text())
                except json.JSONDecodeError:
                    ready = None
            if ready is None:
                time.sleep(0.2)
        url = ready['url']
        print(f'RGB-D input ready: {url}', flush=True)
        print('Initialisation: keep the robot and object still. SPACE freezes the preview; '
              'click the object outline and press Enter.', flush=True)

        inference = ['--device', 'cuda', '--source', 'stream', '--stream-url', url,
                     '--mesh', str(STL), '--mesh-scale', '0.001', '--mesh-color', '255', '255', '255',
                     '--max-frames', '0', '--output', str(pose_dir)]
        if os.environ.get('DISPLAY'):
            inference += ['--display', '--preview']
        else:
            print('DISPLAY is unset: running headless (no preview window). '
                  'Set DISPLAY or use X forwarding to select the object interactively.', flush=True)
        print('Keep this window and terminal open: closing the pose window ends the publisher '
              'and the follow demo then waits for live tracking.', flush=True)
        return run_teeing(pose_python, ROOT / 'upstream' / 'run_portable.py',
                          inference + list(arguments), pose_environment(), run_dir / 'pose.log')
    finally:
        if server.poll() is None:
            if ready and url:
                try:
                    request = urllib.request.Request(url + '/shutdown', method='POST',
                                                     headers={'X-Gen3-Session': ready['session']})
                    urllib.request.urlopen(request, timeout=3).close()
                except Exception:
                    print('Closing the RGB-D input process.', flush=True)
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
        input_log.close()


def main(argv):
    if not argv or argv[0] in ('help', '-h', '--help'):
        print(HELP)
        return 0
    mode, arguments = argv[0], argv[1:]

    if mode == 'setup-control':
        return setup_control()
    if mode == 'setup-camera':
        require(CONTROL_PY, 'python3 run_linux.py setup-control')
        return pip_install(['-r', str(GEN3 / 'requirements-camera.txt')])
    if mode == 'setup-follow':
        require(CONTROL_PY, 'python3 run_linux.py setup-control')
        return pip_install(['-r', str(GEN3 / 'requirements-follow.txt')])
    if mode == 'setup-depth':
        return setup_depth()
    if mode == 'check':
        return check_offline()
    if mode == 'gpu-check':
        return run(require(POSE_PY, 'bash upstream/setup_spark.sh'),
                   ROOT / 'upstream' / 'check_gpu.py', ['--device', 'cuda', '--smoke-test'],
                   pose_environment())
    if mode == 'test':
        control = require(CONTROL_PY, 'python3 run_linux.py setup-control')
        command = [str(control), '-m', 'unittest', 'discover', '-s', str(GEN3 / 'tests'), '-v'] + arguments
        print('+ ' + ' '.join(command), flush=True)
        return subprocess.call(command, cwd=str(ROOT))
    if mode == 'pose':
        return pose(arguments)
    if mode == 'demo':
        return run(require(POSE_PY, 'bash upstream/setup_spark.sh'),
                   ROOT / 'upstream' / 'run_portable.py',
                   ['--device', 'cuda'] + arguments, pose_environment())
    if mode in CONTROL_MODES:
        return run(require(CONTROL_PY, 'python3 run_linux.py setup-control'),
                   GEN3 / CONTROL_MODES[mode], arguments)
    print(HELP)
    return fail(f'unknown mode: {mode}')


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
