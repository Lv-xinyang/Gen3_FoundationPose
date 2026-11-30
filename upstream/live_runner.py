"""Pipelined RGB-D inference, unified cold-start + auto re-localization, and OpenCV display.

Live hotkeys (when --display is enabled):
- R : Force LOST/SEARCHING state and trigger automatic re-localization.
- M : Freeze current frame and manually select the object outline (fallback at any time).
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
from mask_tracker import create_mask_tracker
from object_detector import create_detector
from relocalizer import TrackingStateMachine
from tracking_monitor import TrackingMonitor, project_cad_mask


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


def _save_initial_snapshot(out, rgb, depth, k, mask):
    cv2.imwrite(str(out / 'initial_rgb.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / 'initial_mask.png'), (np.asarray(mask) > 0).astype(np.uint8) * 255)
    np.save(out / 'initial_depth_m.npy', depth)
    np.savetxt(out / 'cam_K.txt', k)


def run_vision_loop(args, frames, est, out, to_origin, bbox):
    from run_vision import preview_live_frame, select_mask, validate_frame
    from Utils import draw_posed_3d_box, draw_xyz_axis

    detector_mode = getattr(args, 'detector', 'cad')
    mesh_color = tuple(args.mesh_color) if getattr(args, 'mesh_color', None) else (235, 235, 235)
    detector = create_detector(
        detector_mode,
        object_diameter_m=float(est.diameter),
        model_path=getattr(args, 'detector_model', None),
        prompt=getattr(args, 'detector_prompt', None),
        mesh_triangles=est.mesh_ori.triangles,
        mesh_color=mesh_color,
        estimator=est,
        descriptor=getattr(args, 'descriptor', 'auto'),
        descriptor_model=getattr(args, 'descriptor_model', None),
        device=DEVICE,
    )
    mask_tracker_mode = getattr(args, 'mask_tracker', 'none')
    mask_tracker = create_mask_tracker(
        mask_tracker_mode,
        model_path=getattr(args, 'sam2_model', None),
        config_name=getattr(args, 'sam2_config', None),
        device=DEVICE,
    )
    box_to_object = np.linalg.inv(to_origin)
    monitor = TrackingMonitor(
        est.mesh_ori.triangles,
        bbox,
        box_to_object,
        depth_tolerance_m=getattr(args, 'depth_tolerance_m', 0.03),
    )
    tracker = TrackingStateMachine(
        est,
        monitor,
        detector,
        mask_tracker=mask_tracker,
        est_iters=args.est_iters,
        track_iters=args.track_iters,
        reloc_iters=getattr(args, 'reloc_iters', 3),
        lost_consecutive_frames=getattr(args, 'lost_frames', 4),
        mask_gate_interval=getattr(args, 'mask_gate_interval', 1),
        mask_iou_threshold=getattr(args, 'mask_iou_threshold', 0.35),
    )

    manual_init = bool(getattr(args, 'manual_init', False))
    auto_cold_start = (
        detector is not None
        and not detector.needs_initial_mask
        and args.source != 'demo'
        and not manual_init
    )
    initial_saved = False

    try:
        if auto_cold_start:
            first = next(frames)
            initial_time = time.perf_counter()
            validate_frame(*first[1:])
            print(
                f'Zero-shot auto cold-start active (detector={detector_mode}); '
                'searching full frame for CAD target from any position/orientation...',
                flush=True,
            )
        else:
            first = preview_live_frame(frames) if args.preview else next(frames)
            initial_time = time.perf_counter()
            if first[-1] is None:
                print('RGB-D frame received. Select the object outline, press Enter, and hold still until the box appears.', flush=True)
                first = (*first[:-1], select_mask(first[1], first[2]))
            validate_frame(*first[1:])
            selected = first[-1] > 0
            depth_ratio = np.count_nonzero(selected & (first[2] > 0)) / max(1, np.count_nonzero(selected))
            print(f'Initial object mask: {depth_ratio:.1%} valid depth; detector={detector_mode}.', flush=True)
            if depth_ratio < 0.2:
                print('WARNING: Most of the selected object has no depth. If the box is wrong, press M to reselect.', flush=True)
            _save_initial_snapshot(out, first[1], first[2], first[3], first[-1])
            initial_saved = True
    except BaseException:
        frames.close()
        raise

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
        nonlocal count, last_logged_state, initial_saved
        frame_id, rgb, depth, k, mask = frame
        validate_frame(rgb, depth, k, mask)

        with command_lock:
            manual_req = pending_commands['manual_init']
            pending_commands['manual_init'] = None
            force_lost = pending_commands['force_lost']
            pending_commands['force_lost'] = False

        start = time.perf_counter()
        if count == 0 and mask is not None:
            step = tracker.initialize(rgb, depth, k, mask)
            stage = 'register'
        elif manual_req is not None:
            m_rgb, m_depth, m_k, m_mask = manual_req
            step = tracker.initialize(m_rgb, m_depth, m_k, m_mask)
            if not initial_saved:
                _save_initial_snapshot(out, m_rgb, m_depth, m_k, m_mask)
                initial_saved = True
            stage = 'register'
        else:
            if force_lost:
                tracker.force_lost('USER_RESET')
            step = tracker.step(rgb, depth, k)
            if step.state == 'TRACKING':
                stage = 'register' if step.relocalized and not initial_saved else 'track'
            elif not tracker.has_locked:
                stage = 'searching'
            else:
                stage = step.state.lower()
        _sync_device()
        elapsed = time.perf_counter() - start

        display_state = 'SEARCHING' if (step.state == 'LOST' and not tracker.has_locked) else step.state
        if display_state != last_logged_state:
            extra = f' via {step.reloc_method}' if step.reloc_method else ''
            print(f'[Vision] {last_logged_state or "INIT"} -> {display_state} ({step.reason}{extra})', flush=True)
            last_logged_state = display_state

        if step.state == 'TRACKING' and step.pose is not None:
            if not initial_saved:
                cad_mask = project_cad_mask(step.pose, k, (rgb.shape[1], rgb.shape[0]), monitor.triangles)
                _save_initial_snapshot(out, rgb, depth, k, cad_mask)
                initial_saved = True
            np.savetxt(out / 'ob_in_cam' / f'{frame_id}.txt', step.pose)
            if publisher:
                if step.relocalized:
                    publisher.reset_depth_offset()
                publisher.publish(frame, step.pose, stage, health=step.health)
        else:
            if publisher:
                lost_reason = f'SEARCHING:{step.reason}' if not tracker.has_locked else step.reason
                publisher.publish_lost(frame, lost_reason, health=step.health)

        writer.writerow(dict(
            frame=frame_id, stage=stage, state=display_state,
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
                        tpl = f' cad={cand.template_score:.2f}' if cand.template_score is not None else ''
                        cv2.putText(vis, f'{cand.source} {cand.score:.2f}{tpl} {cand.median_depth_m:.2f}m',
                                    (x0, max(16, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 0), 1)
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
                        text = ('Searching CAD target (auto cold-start)... | M: manual | Q: quit'
                                if auto_cold_start else 'Initializing pose; keep object still')
                        color = (0, 255, 255)
                    else:
                        step = latest.value
                        age = (now - latest.sample.captured_at) * 1000.0
                        if step.state == 'TRACKING':
                            h_info = step.health or {}
                            inlier = h_info.get('depth_inlier_fraction', 0.0) * 100.0
                            iou_txt = (f' | 2D-IoU {h_info["mask_tracker_iou"]:.2f}'
                                       if h_info.get('mask_tracker_iou') is not None else '')
                            text = (f'TRACKING | {stats["pose_fps"]:.1f} FPS | age {age:.0f}ms | '
                                    f'depth {inlier:.0f}%{iou_txt} | R:reloc M:select Q:quit')
                            color = (0, 220, 255) if step.degraded else (0, 255, 0)
                        elif step.state == 'CONFIRMING':
                            text = f'CONFIRMING lock ({step.reloc_method or "track"})...'
                            color = (0, 220, 255)
                        elif not tracker.has_locked:
                            text = f'SEARCHING CAD ({step.reason}) | place target anywhere | M: manual | Q: quit'
                            color = (0, 220, 255)
                        else:
                            text = f'LOST ({step.reason}) - searching... | M: manual select | Q: quit'
                            color = (0, 60, 255)
                    cv2.rectangle(display, (0, 0), (display.shape[1], 30), (0, 0, 0), -1)
                    cv2.putText(display, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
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
                if key in (ord('m'), ord('M')):
                    raw = pipeline.frames.wait(0, timeout=0)
                    snap = raw[1].value if raw is not None else (latest.sample.value if latest is not None else first)
                    try:
                        new_mask = select_mask(snap[1], snap[2])
                        with command_lock:
                            pending_commands['manual_init'] = (snap[1], snap[2], snap[3], new_mask)
                        print('[Vision] Manual mask selected (M); re-registering.', flush=True)
                    except KeyboardInterrupt:
                        print('[Vision] Manual reselection cancelled.', flush=True)

            if now >= report_at:
                ui_fps = (len(display_times) - 1) / (display_times[-1] - display_times[0]) if len(display_times) > 1 else 0.0
                if latest is None:
                    state_txt = 'SEARCHING' if auto_cold_start else 'INIT'
                elif latest.value.state == 'LOST' and not tracker.has_locked:
                    state_txt = 'SEARCHING'
                else:
                    state_txt = latest.value.state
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
            auto_cold_start=auto_cold_start,
            detector_mode=detector_mode,
            discarded_total=stats['captured'] - stats['processed'],
            display_fps=display_fps,
            tracking_latency_ms_median=float(np.median(ages) * 1000.0) if ages else None,
            measured_pose_fps_meets_target=stats['pose_fps_overall'] >= args.target_fps if stats['processed'] >= 31 else None,
        )
        (out / 'pipeline_metrics.json').write_text(json.dumps(stats, indent=2))
    pipeline.raise_if_failed()
    print(f'Saved {count} updates to {out}; measured={stats["pose_fps"]:.2f} FPS', flush=True)
