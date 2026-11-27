"""Pipelined RGB-D inference, tracking health monitoring, auto re-localization, and OpenCV display.

Live hotkeys (when --display is enabled):
- R : Force LOST state and trigger automatic re-localization.
- M : Freeze current frame and manually re-select the object outline without restarting.
- Q / Esc : Quit cleanly.
"""
from collections import deque
import csv
import json
import threading
import time

import cv2
import numpy as np
import torch

from inference_device import DEVICE
from live_pipeline import LivePipeline
from object_detector import create_detector
from relocalizer import PoseTrackerManager
from tracking_monitor import TrackingMonitor


def replay_offset(frame_id, first_id, index, capture_fps):
    if capture_fps > 0:
        return index / capture_fps
    try:
        offset = (int(frame_id) - int(first_id)) / 1e9
    except ValueError as exc:
        raise ValueError('Timestamp replay requires nanosecond frame IDs; set --capture-fps for other data.') from exc
    if offset < 0:
        raise ValueError('Replay timestamps must be ordered.')
    return offset


def _sync_device():
    if DEVICE == 'mps':
        torch.mps.synchronize()
    elif DEVICE == 'cuda':
        torch.cuda.synchronize()


def _auto_detect_initial_frame(frames, detector, display=False):
    """Scan incoming frames until a neural detector finds an initial object mask."""
    title = 'FoundationPose auto-detecting object... (SPACE manual | Q quit)'
    if display:
        cv2.namedWindow(title)
    try:
        for frame in frames:
            rgb, depth, k = frame[1], frame[2], frame[3]
            cands = detector.detect(rgb, depth, k, max_candidates=1)
            if cands:
                return (*frame[:-1], cands[0].mask)
            if display:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.putText(bgr, 'Auto-detecting object... SPACE: manual select | Q: quit',
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.imshow(title, bgr)
                key = cv2.waitKey(1) & 255
                if key in (13, 32):
                    return frame
                if key in (27, ord('q')):
                    raise KeyboardInterrupt
        raise RuntimeError('RGB-D input ended before an object was detected.')
    finally:
        if display:
            cv2.destroyWindow(title)


def run_live(args, frames, est, out, to_origin, bbox):
    from run_portable import preview_live_frame, select_mask, validate_frame
    from Utils import draw_posed_3d_box, draw_xyz_axis

    detector_mode = getattr(args, 'detector', 'auto')
    detector = create_detector(
        detector_mode,
        object_diameter_m=float(est.diameter),
        model_path=getattr(args, 'detector_model', None),
        prompt=getattr(args, 'detector_prompt', None),
    )
    box_to_object = np.linalg.inv(to_origin)
    monitor = TrackingMonitor(
        est.mesh_ori.triangles,
        bbox,
        box_to_object,
        depth_tolerance_m=getattr(args, 'depth_tolerance_m', 0.03),
    )
    tracker = PoseTrackerManager(
        est,
        monitor,
        detector,
        est_iters=args.est_iters,
        track_iters=args.track_iters,
        reloc_iters=getattr(args, 'reloc_iters', 3),
        lost_consecutive_frames=getattr(args, 'lost_frames', 4),
    )

    try:
        if detector is not None and not detector.needs_initial_mask and args.source != 'demo':
            first = _auto_detect_initial_frame(frames, detector, display=args.display)
        else:
            first = preview_live_frame(frames) if args.preview else next(frames)
        initial_time = time.perf_counter()
        if first[-1] is None:
            print('RGB-D frame received. Select the object outline, press Enter, and hold still until the box appears.', flush=True)
            first = (*first[:-1], select_mask(first[1], first[2]))
        validate_frame(*first[1:])
    except BaseException:
        frames.close()
        raise

    selected = first[-1] > 0
    depth_ratio = np.count_nonzero(selected & (first[2] > 0)) / max(1, np.count_nonzero(selected))
    print(f'Initial object mask: {depth_ratio:.1%} valid depth; auto-relocalize detector={detector_mode}.', flush=True)
    if depth_ratio < 0.2:
        print('WARNING: Most of the selected object has no depth. If the box is wrong, press M to reselect.', flush=True)
    cv2.imwrite(str(out / 'initial_rgb.png'), cv2.cvtColor(first[1], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / 'initial_mask.png'), first[-1].astype(np.uint8) * 255)
    np.save(out / 'initial_depth_m.npy', first[2])
    np.savetxt(out / 'cam_K.txt', first[3])

    registered = threading.Event()
    stop_replay = threading.Event()
    command_lock = threading.Lock()
    pending_commands = {'force_lost': False, 'manual_init': None}

    def source():
        try:
            if args.source == 'demo':
                while not registered.wait(0.05):
                    if stop_replay.is_set():
                        return
                base_time = time.perf_counter()
                for index, frame in enumerate(frames, start=1):
                    deadline = base_time + replay_offset(frame[0], first[0], index, args.capture_fps)
                    if stop_replay.wait(max(0.0, deadline - time.perf_counter())):
                        return
                    yield frame
            else:
                yield from frames
        finally:
            frames.close()

    stream = (out / 'timings.csv').open('w', newline='')
    writer = csv.DictWriter(stream, fieldnames=['frame', 'stage', 'state', 'reason', 'inference_seconds'])
    writer.writeheader()
    count = 0
    last_logged_state = None
    from pose_output import PosePublisher
    publisher = (PosePublisher(out, bbox, box_to_object, est.mesh_ori.triangles)
                 if getattr(args, 'publish_pose', False) else None)

    def infer(frame):
        nonlocal count, last_logged_state
        frame_id, rgb, depth, k, mask = frame
        validate_frame(rgb, depth, k, mask)

        with command_lock:
            manual_init = pending_commands['manual_init']
            pending_commands['manual_init'] = None
            force_lost = pending_commands['force_lost']
            pending_commands['force_lost'] = False

        start = time.perf_counter()
        if count == 0:
            step = tracker.initialize(rgb, depth, k, mask)
            stage = 'register'
        elif manual_init is not None:
            m_rgb, m_depth, m_k, m_mask = manual_init
            step = tracker.initialize(m_rgb, m_depth, m_k, m_mask)
            stage = 'register'
        else:
            if force_lost:
                tracker.force_lost('USER_RESET')
            step = tracker.step(rgb, depth, k)
            stage = 'track' if step.state == 'TRACKING' else step.state.lower()
        _sync_device()
        elapsed = time.perf_counter() - start

        if step.state != last_logged_state:
            extra = f' via {step.reloc_method}' if step.reloc_method else ''
            print(f'[Vision] {last_logged_state or "INIT"} -> {step.state} ({step.reason}{extra})', flush=True)
            last_logged_state = step.state

        if step.state == 'TRACKING' and step.pose is not None:
            np.savetxt(out / 'ob_in_cam' / f'{frame_id}.txt', step.pose)
            if publisher:
                publisher.publish(frame, step.pose, 'register' if count == 0 else 'track', health=step.health)
        else:
            if publisher:
                publisher.publish_lost(frame, step.reason, health=step.health)

        writer.writerow(dict(
            frame=frame_id, stage=stage, state=step.state,
            reason=step.reason, inference_seconds=f'{elapsed:.6f}',
        ))
        stream.flush()
        count += 1
        registered.set()
        return step

    pipeline = LivePipeline(source(), infer, first, max_results=args.max_frames, initial_time=initial_time).start()
    result_version, latest = 0, None
    display_times = deque(maxlen=60)
    ages = deque(maxlen=60)
    display_deadline, report_at = time.perf_counter(), 0.0
    stats = {}
    vis = cv2.cvtColor(first[1], cv2.COLOR_RGB2BGR)
    window_title = 'FoundationPose live | R: reloc | M: manual | Q: quit'
    try:
        while True:
            pipeline.raise_if_failed()
            item = pipeline.results.wait(result_version, timeout=0.001)
            if item is not None:
                result_version, latest = item
                if result_version > 1:
                    ages.append(time.perf_counter() - latest.sample.captured_at)
                frame_id, rgb, depth, k, _ = latest.sample.value
                step = latest.value
                if step.state in ('TRACKING', 'CONFIRMING') and step.pose is not None:
                    image = draw_posed_3d_box(k, img=rgb, ob_in_cam=step.pose @ box_to_object, bbox=bbox)
                    image = draw_xyz_axis(image, ob_in_cam=step.pose, scale=0.05, K=k, is_input_rgb=True)
                    vis = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                else:
                    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    for cand in step.candidates:
                        x0, y0, x1, y1 = cand.bbox_xyxy
                        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 220, 0), 2)
                        cv2.putText(vis, f'cand {cand.score:.2f} {cand.median_depth_m:.2f}m',
                                    (x0, max(16, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)
                if args.save_frames:
                    cv2.imwrite(str(out / 'track_vis' / f'{frame_id}.png'), vis)

            now = time.perf_counter()
            if now >= display_deadline:
                stats = pipeline.stats()
                if args.display:
                    display = vis.copy()
                    if latest is None:
                        raw = pipeline.frames.wait(0, timeout=0)
                        if raw is not None:
                            display = cv2.cvtColor(raw[1].value[1], cv2.COLOR_RGB2BGR)
                        text, color = 'Initializing pose; keep object still', (0, 255, 255)
                    else:
                        step = latest.value
                        age = (now - latest.sample.captured_at) * 1000.0
                        if step.state == 'TRACKING':
                            inlier = (step.health or {}).get('depth_inlier_fraction', 0.0) * 100.0
                            text = (f'TRACKING | {stats["pose_fps"]:.1f} FPS | age {age:.0f}ms | '
                                    f'depth {inlier:.0f}% | R:reloc M:select Q:quit')
                            color = (0, 220, 255) if step.degraded else (0, 255, 0)
                        elif step.state == 'CONFIRMING':
                            text = f'CONFIRMING re-lock ({step.reloc_method or "track"})...'
                            color = (0, 220, 255)
                        else:
                            text = f'LOST ({step.reason}) - searching... | M: manual select | Q: quit'
                            color = (0, 60, 255)
                    cv2.rectangle(display, (0, 0), (display.shape[1], 30), (0, 0, 0), -1)
                    cv2.putText(display, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)
                    cv2.imshow(window_title, display)
                    display_times.append(time.perf_counter())
                display_deadline += 1.0 / args.target_fps
                if display_deadline < now:
                    display_deadline = now + 1.0 / args.target_fps

            if args.display:
                key = cv2.waitKey(1) & 255
                if key in (27, ord('q'), ord('Q')):
                    break
                if key in (ord('r'), ord('R')):
                    with command_lock:
                        pending_commands['force_lost'] = True
                    print('[Vision] Manual auto-relocalization requested (R).', flush=True)
                if key in (ord('m'), ord('M')) and latest is not None:
                    raw = pipeline.frames.wait(0, timeout=0)
                    snap = raw[1].value if raw is not None else latest.sample.value
                    try:
                        new_mask = select_mask(snap[1], snap[2])
                        with command_lock:
                            pending_commands['manual_init'] = (snap[1], snap[2], snap[3], new_mask)
                        print('[Vision] Manual mask selected (M); re-registering.', flush=True)
                    except KeyboardInterrupt:
                        print('[Vision] Manual reselection cancelled.', flush=True)

            if now >= report_at:
                ui_fps = (len(display_times) - 1) / (display_times[-1] - display_times[0]) if len(display_times) > 1 else 0.0
                state_txt = latest.value.state if latest is not None else 'INIT'
                print(f'state={state_txt} capture={stats.get("capture_fps", 0):.1f} '
                      f'pose={stats.get("pose_fps", 0):.1f} display={ui_fps:.1f} FPS; '
                      f'processed={stats.get("processed", 0)} dropped={stats.get("dropped", 0)}', flush=True)
                report_at = now + 1.0

            if pipeline.results.closed and pipeline.results.wait(result_version, timeout=0) is None:
                break
            if not args.display:
                time.sleep(0.002)
    finally:
        stop_replay.set()
        pipeline.stop()
        try:
            if publisher:
                publisher.close()
        finally:
            try:
                pipeline.join()
            finally:
                stream.close()
                cv2.destroyAllWindows()
        stats = pipeline.stats()
        display_fps = (len(display_times) - 1) / (display_times[-1] - display_times[0]) if len(display_times) > 1 else 0.0
        stats.update(
            target_fps=args.target_fps,
            display_enabled=args.display,
            discarded_total=stats['captured'] - stats['processed'],
            display_fps=display_fps,
            tracking_latency_ms_median=float(np.median(ages) * 1000.0) if ages else None,
            measured_pose_fps_meets_target=stats['pose_fps_overall'] >= args.target_fps if stats['processed'] >= 31 else None,
        )
        (out / 'pipeline_metrics.json').write_text(json.dumps(stats, indent=2))
    pipeline.raise_if_failed()
    print(f'Saved {count} updates to {out}; measured={stats["pose_fps"]:.2f} FPS', flush=True)
