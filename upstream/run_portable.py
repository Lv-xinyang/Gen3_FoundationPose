"""FoundationPose model-based inference on CUDA/MPS/CPU, with optional RealSense RGB-D."""
import argparse
import csv
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


class CameraCaptureError(RuntimeError):
    """Camera SDK failure, reported without masking it during cleanup."""


def prepare_cuda_renderer(progress_interval_s=5.):
    started = time.perf_counter()
    finished = threading.Event()

    def report_progress():
        while not finished.wait(progress_interval_s):
            print(f'Preparing CUDA renderer: {time.perf_counter() - started:.0f}s elapsed.', flush=True)

    print('Preparing the CUDA renderer. A cache rebuild can take a few minutes.', flush=True)
    progress = threading.Thread(target=report_progress, name='cuda-renderer-progress', daemon=True)
    progress.start()
    try:
        import nvdiffrast.torch as dr
        # This loads the native plugin without creating a rasterizer context.
        dr.get_log_level()
    except Exception as exc:
        raise RuntimeError(f'CUDA renderer preparation failed: {exc}') from exc
    finally:
        finished.set()
        progress.join()
    elapsed = time.perf_counter() - started
    print(f'CUDA renderer ready in {elapsed:.2f}s.', flush=True)
    return elapsed


def load_object_mesh(path, scale, color=None):
    import trimesh
    mesh = trimesh.load(path, force='mesh')
    mesh.apply_scale(scale)
    if color is not None:
        if len(color) != 3 or any(c < 0 or c > 255 for c in color):
            raise ValueError('Mesh color requires three RGB values in 0–255.')
        rgba = np.tile([*color, 255], (len(mesh.vertices), 1)).astype(np.uint8)
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=rgba)
    return mesh


def realsense_depth_metres(raw_depth, scale, min_depth=.1, max_depth=3.):
    """Convert Z16; reject zero, saturated values and the configured work range."""
    if not np.isfinite(scale) or scale <= 0 or not 0 <= min_depth < max_depth or not np.isfinite(max_depth):
        raise ValueError('Depth scale and working range must be finite and positive.')
    depth = raw_depth.astype(np.float32)*scale
    # Allow float32 conversion roundoff at inclusive working-range limits.
    epsilon = 4*np.finfo(np.float32).eps*max_depth
    valid = (raw_depth > 0) & (raw_depth < 65535) & np.isfinite(depth) & (depth >= min_depth-epsilon) & (depth <= max_depth+epsilon)
    np.clip(depth, min_depth, max_depth, out=depth)
    depth[~valid] = 0
    return depth


def validate_frame(rgb, depth, k, mask=None):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
        raise ValueError('RGB and aligned depth must have matching H×W dimensions.')
    if rgb.dtype != np.uint8 or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError('RGB must be uint8; depth must be floating point in metres.')
    if not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError('Depth must be finite and nonnegative; invalid pixels must be zero.')
    if np.count_nonzero((depth >= .001) & (depth < 100)) < 4:
        raise ValueError('Frame has fewer than four valid depth pixels; stop and reinitialize.')
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError('Camera intrinsics must be a finite 3×3 matrix with positive focal lengths.')
    if mask is not None:
        if mask.shape != depth.shape or np.count_nonzero((mask > 0) & (depth >= .001) & (depth < 100)) < 4:
            raise ValueError('Initial object mask must match the image and contain at least four valid depth pixels.')


def make_output_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    for name in ('ob_in_cam', 'track_vis'):
        (path / name).mkdir()
    return path


def color_rectification_maps(k, coeffs, size, model):
    """Map pinhole output pixels to color pixels using SDK forward distortion.

    Modified/Inverse Brown follow rs2_project_point_to_pixel in librealsense
    src/rs.cpp; their tangential terms differ from standard OpenCV Brown.
    """
    if model == 'brown_conrady':
        return cv2.initUndistortRectifyMap(k, np.asarray(coeffs), None, k, size, cv2.CV_32FC1)
    u, v = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
    if model == 'none':
        return u, v
    if model not in ('modified_brown_conrady', 'inverse_brown_conrady'):
        raise ValueError(f'Unsupported color distortion model: {model}')
    x, y = (u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1]
    r2 = x*x+y*y
    a, b, p1, p2, c = coeffs
    factor = 1+a*r2+b*r2*r2+c*r2*r2*r2
    x, y = x*factor, y*factor
    dx = x+2*p1*x*y+p2*(r2+2*x*x)
    dy = y+2*p2*x*y+p1*(r2+2*y*y)
    return (dx*k[0, 0]+k[0, 2]).astype(np.float32), (dy*k[1, 1]+k[1, 2]).astype(np.float32)


def demo_frames(scene):
    k = np.loadtxt(scene / 'cam_K.txt').astype(np.float32).reshape(3, 3)
    files = sorted((scene / 'rgb').glob('*.png'))
    if not files:
        raise FileNotFoundError(f'No RGB frames found in {scene / "rgb"}')
    for i, file in enumerate(files):
        bgr = cv2.imread(str(file), cv2.IMREAD_COLOR)
        raw = cv2.imread(str(scene / 'depth' / file.name), cv2.IMREAD_UNCHANGED)
        if bgr is None or raw is None:
            raise FileNotFoundError(f'Missing/unreadable RGB or depth: {file.name}')
        mask = None
        if i == 0:
            mask = cv2.imread(str(scene / 'masks' / file.name), cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise FileNotFoundError(f'Missing first-frame mask: {file.name}')
            if mask.ndim == 3:
                mask = mask.max(axis=2)
            mask = mask > 0
        yield file.stem, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), raw.astype(np.float32) / 1000., k, mask


def preview_live_frame(frames):
    """Show fresh RGB and depth before freezing the exact initialization pair."""
    title = 'FoundationPose preview: SPACE freeze; Q quit'
    cv2.namedWindow(title)
    try:
        for frame in frames:
            rgb, depth = frame[1:3]
            color = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            valid = depth > 0
            heat = cv2.applyColorMap(np.uint8(np.clip(depth / 2., 0, 1) * 255), cv2.COLORMAP_TURBO)
            heat[~valid] = 0
            cv2.putText(color, 'SPACE: freeze and select object | Q: quit', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            cv2.putText(heat, 'Depth: black means missing; keep object fully visible', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            cv2.imshow(title, np.hstack((color, heat)))
            key = cv2.waitKey(1) & 255
            if key in (13, 32):
                return frame
            if key in (27, ord('q')) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt
        raise RuntimeError('RGB-D input ended before a frame was selected.')
    finally:
        cv2.destroyWindow(title)


def select_mask(rgb, depth=None):
    """Freeze first frame and trace object outline; no segmentation model required."""
    points = []
    title = 'Object mask: click outline; Enter accept; R reset; Q cancel'
    cv2.namedWindow(title)

    def click(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))

    cv2.setMouseCallback(title, click)
    try:
        while True:
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if points:
                cv2.polylines(image, [np.array(points, np.int32)], len(points) >= 3, (0, 255, 0), 2)
            if depth is not None and len(points) >= 3:
                region = np.zeros(rgb.shape[:2], np.uint8)
                cv2.fillPoly(region, [np.array(points, np.int32)], 1)
                valid = (region > 0) & (depth > 0)
                ratio = np.count_nonzero(valid) / max(1, np.count_nonzero(region))
                distance = f'{np.median(depth[valid]):.2f}m' if valid.any() else 'missing'
                text = f'Object depth {ratio:.0%}; median {distance}. Keep camera and object still.'
                cv2.putText(image, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1)
            cv2.imshow(title, image)
            key = cv2.waitKey(30) & 255
            if key in (13, 32) and len(points) >= 3:
                mask = np.zeros(rgb.shape[:2], np.uint8)
                cv2.fillPoly(mask, [np.array(points, np.int32)], 1)
                return mask.astype(bool)
            if key == ord('r'):
                points.clear()
            if key in (27, ord('q')) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt
    finally:
        cv2.destroyWindow(title)


def realsense_frames(args):
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise RuntimeError('pyrealsense2 is not installed for this Python. See README_WINDOWS.md for setup.') from exc
    pipeline, cfg = rs.pipeline(), rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    started = False
    try:
        profile = pipeline.start(cfg)
        started = True
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], np.float32)
        model = str(intr.model).split('.')[-1]
        map_x, map_y = color_rectification_maps(k, intr.coeffs, (intr.width, intr.height), model)
        for _ in range(30):
            pipeline.wait_for_frames(10000)
        i = 0
        while True:
            frames = align.process(pipeline.wait_for_frames(10000))
            color, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not depth_frame:
                continue
            rgb = np.asanyarray(color.get_data()).copy()
            depth = realsense_depth_metres(np.asanyarray(depth_frame.get_data()), scale, args.min_depth, args.max_depth)
            rgb = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR)
            depth = cv2.remap(depth, map_x, map_y, cv2.INTER_NEAREST)
            # The exact frozen first RGB-D pair is used for mask creation and registration.
            yield f'{i:06d}', rgb, depth, k, None
            i += 1
    except RuntimeError as exc:
        raise CameraCaptureError(
            'RealSense capture stopped. Check the camera USB connection and close '
            'other camera applications, then restart. SDK error: ' + str(exc)
        ) from exc
    finally:
        if started:
            try:
                pipeline.stop()
            except RuntimeError as exc:
                # On unplug/reset, the SDK may already have stopped internally.
                # Preserve the original capture failure (or normal user exit).
                logging.warning('RealSense cleanup after stream ended: %s', exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['demo', 'realsense', 'stream'], default='demo')
    parser.add_argument('--stream-url', default='http://127.0.0.1:8765', help='Local Windows RGB-D server URL for WSL inference.')
    parser.add_argument('--scene', type=Path, default=ROOT / 'demo_data/mustard0')
    parser.add_argument('--mesh', type=Path, help='Required for your own RealSense object; mesh dimensions in metres.')
    parser.add_argument('--mesh-scale', type=float, default=1., help='Use 0.001 for a mesh authored in millimetres.')
    parser.add_argument('--mesh-color', type=int, nargs=3, metavar=('R', 'G', 'B'), help='Override mesh appearance with an RGB color in 0–255; useful for untextured STL.')
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--render-batch-size', type=int, default=32, help='Maximum candidate poses per render call; reduce for smaller GPUs.')
    parser.add_argument('--max-frames', type=int, default=3, help='0 runs all frames; default is a short validation.')
    parser.add_argument('--est-iters', type=int, default=5)
    parser.add_argument('--track-iters', type=int, default=2)
    parser.add_argument('--reloc-iters', type=int, default=3, help='Refiner iterations during global automatic re-localization.')
    parser.add_argument('--detector', choices=['auto', 'yolo', 'none'], default='auto',
                        help='2D object detector for automatic re-localization: auto (built-in RGB-D appearance), yolo (ultralytics), or none.')
    parser.add_argument('--detector-model', type=Path, default=None, help='Model weights path (.pt) when --detector yolo.')
    parser.add_argument('--detector-prompt', default=None, help='Optional text class prompt for open-vocabulary YOLO/YOLOE models.')
    parser.add_argument('--lost-frames', type=int, default=4, help='Consecutive bad frames before entering LOST state.')
    parser.add_argument('--depth-tolerance-m', type=float, default=0.03, help='CAD surface-to-depth consistency tolerance in metres.')
    parser.add_argument('--output', type=Path, help='Must not already exist.')
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--preview', action='store_true', help='Show live RGB/depth first; SPACE freezes a frame for mask selection.')
    parser.add_argument('--pipeline', action='store_true', help='Replay demo data through the live capture/inference pipeline; always enabled for RealSense.')
    parser.add_argument('--target-fps', type=float, default=10., help='Display refresh target and measured pose throughput target.')
    parser.add_argument('--capture-fps', type=float, default=0., help='0 preserves demo nanosecond timestamps; positive values override replay rate. RealSense uses 30Hz.')
    parser.add_argument('--save-frames', action='store_true', help='Also save live/replay overlay images; can reduce display throughput.')
    parser.add_argument('--publish-pose', action='store_true', help='Publish pose and coarse depth support for local preview/follow consumers; this process does not control a robot.')
    parser.add_argument('--serial', help='Optional RealSense serial number.')
    parser.add_argument('--min-depth', type=float, default=.1, help='RealSense minimum accepted depth in metres.')
    parser.add_argument('--max-depth', type=float, default=3., help='RealSense maximum accepted depth in metres.')
    parser.add_argument('--check', action='store_true', help='Check weights, inputs and selected torch backend without inference.')
    args = parser.parse_args()
    if args.mesh_color is not None and any(c < 0 or c > 255 for c in args.mesh_color):
        parser.error('--mesh-color requires three integers in 0–255.')
    if not np.isfinite(args.min_depth) or not np.isfinite(args.max_depth) or not 0 <= args.min_depth < args.max_depth:
        parser.error('Depth limits must be finite and satisfy 0 <= min-depth < max-depth.')
    if not np.isfinite(args.target_fps) or not np.isfinite(args.capture_fps) or args.target_fps <= 0 or args.capture_fps < 0:
        parser.error('Target FPS must be positive and replay FPS nonnegative; both must be finite.')
    if min(args.batch_size, args.render_batch_size) < 1 or min(args.est_iters, args.track_iters, args.reloc_iters, args.lost_frames) < 1 or args.max_frames < 0 or not np.isfinite(args.mesh_scale) or args.mesh_scale <= 0 or not np.isfinite(args.depth_tolerance_m) or args.depth_tolerance_m <= 0:
        parser.error('Batch size, iteration counts, lost-frames, depth tolerance and mesh scale must be positive; max-frames must be nonnegative.')
    if args.detector == 'yolo' and args.detector_model is None:
        parser.error('--detector yolo requires --detector-model <weights.pt>.')
    if args.source in ('realsense', 'stream') and args.mesh is None:
        parser.error('--mesh is required for RealSense; use the model of the physical object you will track.')
    if args.preview and (not args.display or args.source == 'demo'):
        parser.error('--preview requires --display and a live camera source.')
    os.environ['FOUNDATIONPOSE_DEVICE'] = args.device
    os.environ['FOUNDATIONPOSE_BATCH_SIZE'] = str(args.batch_size)
    os.environ['FOUNDATIONPOSE_RENDER_BATCH_SIZE'] = str(args.render_batch_size)
    print('[1/4] Loading PyTorch and selecting the device (60 second timeout)...', flush=True)
    import faulthandler
    # A stalled native import cannot reliably be interrupted by a Python
    # signal handler. The watchdog prints the stack and exits the process;
    # the Windows launcher then releases the camera in its finally block.
    faulthandler.dump_traceback_later(60, exit=True)
    try:
        from inference_device import DEVICE
        import torch
    finally:
        faulthandler.cancel_dump_traceback_later()
    mesh_path = args.mesh or args.scene / 'mesh/textured_simple.obj'
    required = [mesh_path]
    for stamp in ('2023-10-28-18-33-37', '2024-01-11-20-02-45'):
        required += [ROOT / 'weights' / stamp / name for name in ('config.yml', 'model_best.pth')]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        parser.error('Missing inputs:\n' + '\n'.join(missing))
    if args.source == 'demo':
        first = next(demo_frames(args.scene))
        validate_frame(*first[1:])
    elif args.source == 'realsense':
        import importlib.util
        if importlib.util.find_spec('pyrealsense2') is None:
            parser.error('pyrealsense2 is unavailable. See README_WINDOWS.md.')
    elif args.source == 'stream' and args.check:
        from rgbd_stream import stream_frames
        checked_frames = stream_frames(args.stream_url)
        try:
            checked = next(checked_frames)
            validate_frame(*checked[1:])
            print(f'RGB-D input OK: frame={checked[0]}, RGB={checked[1].shape}, '
                  f'depth={checked[2].shape} {checked[2].dtype} metres, '
                  f'valid={np.count_nonzero(checked[2])/checked[2].size:.1%}', flush=True)
        finally:
            checked_frames.close()
    print(f'device={DEVICE}; torch={torch.__version__}; mesh={mesh_path}', flush=True)
    if args.check:
        return
    print('[2/4] Loading pose estimation libraries (120 second startup timeout)...', flush=True)
    faulthandler.dump_traceback_later(120, exit=True)
    from estimater import FoundationPose
    from Utils import draw_posed_3d_box, draw_xyz_axis, set_seed
    import trimesh
    logging.getLogger().setLevel(logging.WARNING)
    set_seed(0)
    out = make_output_dir(args.output or ROOT / 'debug' / f'portable-{time.time_ns()}')
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    metadata.update(device=DEVICE, torch=torch.__version__, mesh=str(mesh_path), pose_convention='object_to_camera; OpenCV axes; translation in metres')
    (out / 'run.json').write_text(json.dumps(metadata, indent=2))
    print('[3/4] Loading the mesh and pretrained model weights...', flush=True)
    mesh = load_object_mesh(mesh_path, args.mesh_scale, args.mesh_color)
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents/2, extents/2])
    started = time.perf_counter()
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                         mesh=mesh, debug=0, debug_dir=str(out))
    faulthandler.cancel_dump_traceback_later()
    print(f'Initialization: {time.perf_counter()-started:.2f}s; {len(est.rot_grid)} hypotheses; output={out}', flush=True)
    if DEVICE == 'cuda':
        metadata['renderer_prepare_seconds'] = prepare_cuda_renderer()
        (out / 'run.json').write_text(json.dumps(metadata, indent=2))
    if args.source == 'stream':
        from rgbd_stream import stream_frames
        frames = stream_frames(args.stream_url)
    else:
        frames = demo_frames(args.scene) if args.source == 'demo' else realsense_frames(args)
    if args.source != 'demo' or args.pipeline:
        print('[4/4] Waiting for an RGB-D frame; the object selection window opens next.', flush=True)
        from live_runner import run_live
        run_live(args, frames, est, out, to_origin, bbox)
        return
    processed = 0
    try:
        with (out / 'timings.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['frame', 'stage', 'inference_seconds'])
            writer.writeheader()
            for i, (frame_id, rgb, depth, k, mask) in enumerate(frames):
                validate_frame(rgb, depth, k, mask)
                if i == 0:
                    cv2.imwrite(str(out / 'initial_rgb.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(out / 'initial_mask.png'), mask.astype(np.uint8)*255)
                    np.save(out / 'initial_depth_m.npy', depth)
                    np.savetxt(out / 'cam_K.txt', k)
                start = time.perf_counter()
                if i == 0:
                    pose = est.register(K=k, rgb=rgb, depth=depth, ob_mask=mask, iteration=args.est_iters)
                else:
                    pose = est.track_one(K=k, rgb=rgb, depth=depth, iteration=args.track_iters)
                if DEVICE == 'mps':
                    torch.mps.synchronize()
                elif DEVICE == 'cuda':
                    torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                if not np.isfinite(pose).all() or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=.01):
                    raise RuntimeError(f'Invalid predicted pose in frame {frame_id}')
                np.savetxt(out / 'ob_in_cam' / f'{frame_id}.txt', pose)
                vis = draw_posed_3d_box(k, img=rgb, ob_in_cam=pose @ np.linalg.inv(to_origin), bbox=bbox)
                vis = draw_xyz_axis(vis, ob_in_cam=pose, scale=.05, K=k, is_input_rgb=True)
                bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out / 'track_vis' / f'{frame_id}.png'), bgr)
                stage = 'register' if i == 0 else 'track'
                writer.writerow(dict(frame=frame_id, stage=stage, inference_seconds=f'{elapsed:.6f}'))
                stream.flush()
                print(f'{frame_id}: {stage} {elapsed:.3f}s ({1/elapsed:.2f} inference FPS)', flush=True)
                processed += 1
                if args.display:
                    cv2.imshow('FoundationPose portable', bgr)
                    if cv2.waitKey(1) & 255 in (27, ord('q')):
                        break
                if args.max_frames and processed >= args.max_frames:
                    break
    finally:
        frames.close()
        cv2.destroyAllWindows()
    print(f'Saved {processed} frames to {out}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped by user.', flush=True)
    except CameraCaptureError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
