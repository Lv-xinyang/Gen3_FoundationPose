"""Receive native Gen3 16-bit depth over RTSP; no Kortex/control connection."""
import argparse
from collections import deque
import datetime as dt
import json
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from camera import receive_rate, write_png
from platform_io import launcher_hint
from probe import ROOT, output_directory, robot_address, save_json

WINDOW = 'Gen3 depth | S save | Q / Esc exit'
WARMUP_SECONDS = 2.0
_DLL_DIRECTORIES = []


def load_gstreamer():
    try:
        if os.name == 'nt' and not _DLL_DIRECTORIES:
            import gstreamer_plugins_libs
            # The official wheel keeps this dependency outside its bin folder.
            # Retain the directory handle so Windows can resolve it during RTSP.
            proxy_dir = Path(gstreamer_plugins_libs.__file__).parent / 'lib' / 'libproxy'
            if proxy_dir.is_dir():
                _DLL_DIRECTORIES.append(os.add_dll_directory(str(proxy_dir)))
                os.environ['PATH'] = str(proxy_dir) + os.pathsep + os.environ.get('PATH', '')
        import gi
        gi.require_version('Gst', '1.0')
        gi.require_version('GstVideo', '1.0')
        from gi.repository import Gst, GstVideo
    except (ImportError, ValueError) as exc:
        raise RuntimeError(f'Depth components missing. Install them with: {launcher_hint("setup-depth")}') from exc
    Gst.init(None)
    missing = [name for name in ('rtspsrc', 'rtpgstdepay', 'appsink')
               if Gst.ElementFactory.find(name) is None]
    if missing:
        raise RuntimeError(f'Missing GStreamer elements: {missing}')
    return Gst, GstVideo


def decode_depth(data, width, height, stride, offset=0):
    """Copy a little-endian GRAY16 plane, including explicit row padding."""
    if min(width, height) <= 0 or width > 4096 or height > 4096:
        raise ValueError('Unexpected depth dimensions.')
    if stride < width * 2 or offset < 0:
        raise ValueError('Invalid depth row stride or offset.')
    required = offset + (height - 1) * stride + width * 2
    if len(data) < required:
        raise ValueError('Truncated depth frame.')
    return np.ndarray((height, width), dtype='<u2', buffer=data,
                      offset=offset, strides=(stride, 2)).copy()


def depth_stats(depth, scale):
    valid = depth[depth != 0]
    stats = {'nonzero_fraction': float(np.count_nonzero(depth) / depth.size),
             'min_nonzero_raw': int(valid.min()) if valid.size else None,
             'max_raw': int(depth.max()), 'median_nonzero_m': None,
             'p05_nonzero_m': None, 'p95_nonzero_m': None}
    if valid.size:
        p05, median, p95 = np.percentile(valid, [5, 50, 95]) * scale
        stats.update(p05_nonzero_m=float(p05), median_nonzero_m=float(median),
                     p95_nonzero_m=float(p95))
    return stats


def calibration_snapshot(path, ip):
    if path is None:
        candidates = sorted((ROOT / 'upstream' / 'debug').glob('gen3-state-*/report.json'),
                            key=lambda p: p.stat().st_mtime, reverse=True)
        path = next((p for p in candidates
                     if json.loads(p.read_text(encoding='utf-8')).get('completed')), None)
    if path is None:
        raise ValueError(f'No completed state report. Run "{launcher_hint("read-state")}" first.')
    report = json.loads(path.read_text(encoding='utf-8'))
    if not report.get('completed') or report.get('robot_ip') != ip:
        raise ValueError('State report is incomplete or belongs to a different IP.')
    vision = report['metadata']['vision']
    scale = float(vision['depth_units_option_raw']['value'])
    if not np.isfinite(scale) or not 0 < scale <= 0.1:
        raise ValueError('Invalid recorded depth unit.')
    resolution = vision['depth']['settings']['resolution'].removeprefix('RESOLUTION_')
    width, height = map(int, resolution.split('x'))
    return {'source_report': str(path.resolve()), 'host_time_utc': report.get('host_time_utc'),
            'robot_ip': ip, 'depth_unit_m': scale, 'depth_resolution': [width, height],
            'vision': vision,
            'note': 'Previously read configuration, not refreshed during depth capture. '
                    'Rerun read-state if vision settings or the robot have changed.'}


def preview_image(depth, scale, near, far):
    values = np.clip((depth.astype(np.float32) * scale - near) / (far - near), 0, 1)
    display = cv2.applyColorMap(np.uint8(values * 255), cv2.COLORMAP_TURBO)
    display[depth == 0] = 0
    return display


class DepthReader(threading.Thread):
    MAX_RESTARTS = 5
    RESTART_DELAY_S = 2.0

    def __init__(self, ip, out, expected_size):
        super().__init__(daemon=True)
        self.Gst, self.GstVideo = load_gstreamer()
        self.ip, self.out, self.expected_size = ip, out, expected_size
        self.stop_event, self.lock = threading.Event(), threading.Lock()
        self.latest, self.error, self.caps = None, None, None
        self.count, self.measured_ns, self.recent_ns, self.pts = 0, [], deque(maxlen=60), []
        self.restarts, self.pipeline = [], None
        self._build()

    def _build(self):
        # Keep the source's GRAY16_LE samples; never convert them to an 8-bit video.
        self.pipeline = self.Gst.parse_launch(
            f'rtspsrc location=rtsp://{self.ip}/depth protocols=tcp latency=100 '
            'tcp-timeout=5000000 teardown-timeout=1000000000 ! rtpgstdepay ! '
            'video/x-raw,format=GRAY16_LE ! appsink name=depth_sink '
            'max-buffers=1 drop=true sync=false wait-on-eos=false')
        self.sink = self.pipeline.get_by_name('depth_sink')
        self.bus = self.pipeline.get_bus()

    def _teardown(self):
        if self.pipeline is not None:
            try:
                self.pipeline.set_state(self.Gst.State.NULL)
            except Exception:
                pass

    def run(self):
        """Reconnect a stalled depth stream instead of ending the whole capture."""
        attempts = 0
        try:
            while not self.stop_event.is_set():
                try:
                    self._capture_once()
                    return
                except (TimeoutError, RuntimeError) as exc:
                    if self.stop_event.is_set():
                        return
                    attempts += 1
                    self.restarts.append(dict(attempt=attempts,
                                              reason=f'{type(exc).__name__}: {exc}',
                                              host_s=time.monotonic()))
                    if attempts > self.MAX_RESTARTS:
                        raise
                    print(f'Depth stream stalled ({exc}); reconnecting '
                          f'{attempts}/{self.MAX_RESTARTS}.', flush=True)
                    self._teardown()
                    time.sleep(self.RESTART_DELAY_S)
                    self._build()
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
        finally:
            self._teardown()

    def _capture_once(self):
        Gst, first_ns = self.Gst, None
        try:
            if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                raise RuntimeError('Could not start the depth stream.')
            last_frame = time.monotonic()
            # Append: a reconnect must keep the frames already logged.
            with (self.out / 'frames.jsonl').open('a', encoding='utf-8') as log:
                while not self.stop_event.is_set():
                    message = self.bus.timed_pop_filtered(0, Gst.MessageType.ERROR | Gst.MessageType.EOS)
                    if message:
                        if message.type == Gst.MessageType.ERROR:
                            error, detail = message.parse_error()
                            raise RuntimeError(f'{error.message}; {detail}')
                        raise RuntimeError('Depth stream ended.')
                    sample = self.sink.emit('try-pull-sample', 100_000_000)
                    if sample is None:
                        # Reconnect quickly: the pairing layer waits 15 s, and a
                        # restart needs ~2 s delay plus warmup after this.
                        if time.monotonic() - last_frame > (12 if first_ns is None else 2.5):
                            raise TimeoutError('No depth frames. Check connectivity and close other depth viewers.')
                        continue
                    now = time.monotonic_ns()
                    last_frame = time.monotonic()
                    caps = sample.get_caps()
                    structure = caps.get_structure(0)
                    if structure.get_string('format') != 'GRAY16_LE':
                        raise ValueError('Expected native GRAY16_LE depth.')
                    info = self.GstVideo.VideoInfo.new_from_caps(caps)
                    if info is None or [info.width, info.height] != self.expected_size:
                        raise ValueError('Depth resolution differs from the state report; rerun read-state.')
                    caps_text = caps.to_string()
                    if self.caps is not None and caps_text != self.caps:
                        raise ValueError('Depth stream format changed during capture.')
                    self.caps = caps_text
                    buffer = sample.get_buffer()
                    meta = self.GstVideo.buffer_get_video_meta(buffer)
                    stride = meta.stride[0] if meta else info.stride[0]
                    offset = meta.offset[0] if meta else info.offset[0]
                    depth = decode_depth(buffer.extract_dup(0, buffer.get_size()),
                                         info.width, info.height, stride, offset)
                    if first_ns is None:
                        first_ns = now
                    measured = now - first_ns >= WARMUP_SECONDS * 1e9
                    self.count += 1
                    pts = int(buffer.pts) if buffer.pts != Gst.CLOCK_TIME_NONE else None
                    entry = {'received_frame_index': self.count, 'host_receive_monotonic_ns': now,
                             'gstreamer_pts_ns': pts, 'measured_after_warmup': measured,
                             'width': info.width, 'height': info.height, 'stride_bytes': stride}
                    log.write(json.dumps(entry) + '\n')
                    if self.count % 30 == 0:
                        log.flush()
                    with self.lock:
                        if measured:
                            self.measured_ns.append(now)
                            self.recent_ns.append(now)
                            self.pts.append(pts)
                        self.latest = (depth, entry)
        finally:
            # Let failures propagate to run(), which owns the reconnect policy.
            self._teardown()

    def current(self):
        with self.lock:
            return self.latest, receive_rate(self.recent_ns), self.measured_ns[0] if self.measured_ns else None


def capture(args):
    out = output_directory(args.output, prefix='depth')
    report = {'robot_ip': args.ip, 'source': f'rtsp://{args.ip}/depth',
              'host_time_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'scope': 'Depth RTSP receive only; no robot control or camera setting changes.',
              'completed': False, 'saved_images': [], 'requested_measurement_seconds': args.seconds,
              'warmup_seconds': WARMUP_SECONDS,
              'preview_range_m': [args.near, args.far],
              'limitations': [
                  'Raw uint16 PNG values use the depth unit recorded in calibration_snapshot.json.',
                  'Zero means missing depth. Nonzero does not by itself establish measurement accuracy.',
                  'Preview colors are visualization only; the raw depth PNG is the measurement data.',
                  'Frames are in the depth camera coordinates; no RGB alignment or time pairing is done.',
                  'Host receive time and GStreamer PTS are not verified camera exposure timestamps.',
                  'Measured FPS counts samples delivered to this application, not guaranteed sensor FPS.']}
    reader, user_stopped = None, False
    save_json(out / 'report.json', report)
    print(f'Output folder: {out}', flush=True)

    def save_packet(name, packet):
        depth, entry = packet
        raw_name, preview_name = f'{name}_raw.png', f'{name}_preview.png'
        write_png(out / raw_name, depth)
        write_png(out / preview_name, preview_image(depth, scale, args.near, args.far))
        saved = {'raw_file': raw_name, 'preview_file': preview_name, **entry,
                 'statistics': depth_stats(depth, scale)}
        report['saved_images'].append(saved)
        return saved

    try:
        snapshot = calibration_snapshot(args.state_report, args.ip)
        scale = snapshot['depth_unit_m']
        report['depth_unit_m'] = scale
        report['calibration_source'] = snapshot['source_report']
        save_json(out / 'calibration_snapshot.json', snapshot)
        reader = DepthReader(args.ip, out, snapshot['depth_resolution'])
        report['gstreamer_version'] = reader.Gst.version_string()
        reader.start()
        print(f'Receiving raw depth; recorded unit = {scale} m. No motion commands.', flush=True)
        if not args.no_preview:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            print('S: save 16-bit depth and preview. Q/Esc: exit. Black pixels have no depth.', flush=True)
        first_saved, last_saved_at = False, float('-inf')
        last_progress = time.monotonic()
        while True:
            if reader.error:
                raise RuntimeError(reader.error)
            packet, fps, measurement_start = reader.current()
            if packet is None:
                if not reader.is_alive():
                    raise RuntimeError('Depth reader exited without an image.')
                time.sleep(0.01)
                continue
            depth, entry = packet
            if entry['measured_after_warmup'] and not first_saved:
                saved = save_packet('first_depth', packet)
                print('First frame:', json.dumps(saved['statistics']), flush=True)
                first_saved = True
            if not args.no_preview:
                colored = preview_image(depth, scale, args.near, args.far)
                display = cv2.copyMakeBorder(colored, 55, 0, 0, 0, cv2.BORDER_CONSTANT)
                age = (time.monotonic_ns() - entry['host_receive_monotonic_ns']) / 1e9
                label = f'{depth.shape[1]}x{depth.shape[0]} | {fps:.1f} FPS | S save / Q exit'
                color = (0, 220, 0)
                if age > 0.5:
                    label, color = f'NO RECENT DEPTH ({age:.1f}s)', (0, 0, 255)
                cv2.putText(display, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                center = int(depth[depth.shape[0] // 2, depth.shape[1] // 2])
                value = f'{center * scale:.3f} m' if center else 'missing'
                cv2.putText(display, f'Center: {value} | colors: {args.near:.2f}..{args.far:.2f} m',
                            (8, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    user_stopped = True
                    break
                # Debounce a held S key; saving never changes the measurement values.
                if key in (ord('s'), ord('S')) and time.monotonic() - last_saved_at >= 1:
                    name = f'depth_{entry["received_frame_index"]:06d}_{time.time_ns()}'
                    save_packet(name, packet)
                    last_saved_at = time.monotonic()
                    print(f'Saved: {out / (name + "_raw.png")}', flush=True)
            else:
                time.sleep(0.005)
            if time.monotonic() - last_progress >= 5:
                print(f'Depth receive: {fps:.1f} FPS', flush=True)
                last_progress = time.monotonic()
            if measurement_start and time.monotonic_ns() - measurement_start >= args.seconds * 1e9:
                break
    except KeyboardInterrupt:
        user_stopped = True
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if reader is not None:
            reader.stop_event.set()
            if reader.ident is not None:
                reader.join(timeout=8)
            if reader.is_alive():
                report['error'] = 'Depth reader did not stop within its timeout.'
            else:
                times = reader.measured_ns
                report.update(measured_frames=len(times), measured_receive_fps=receive_rate(times),
                              actual_caps=reader.caps, decoded_frames_including_warmup=reader.count,
                              measurement_span_seconds=(times[-1] - times[0]) / 1e9 if len(times) > 1 else 0,
                              largest_receive_gap_ms=max(((b - a) / 1e6 for a, b in zip(times, times[1:])), default=None))
                pts = reader.pts
                report['pts_advancing_observed'] = bool(len(pts) > 1 and all(p is not None for p in pts) and max(pts) > min(pts))
                packet, _, _ = reader.current()
                if packet:
                    try:
                        save_packet('last_depth', packet)
                    except Exception as exc:
                        report['error'] = f'Depth save failed: {exc}'
                if reader.error:
                    report['error'] = reader.error
                report['depth_restarts'] = reader.restarts
        if not args.no_preview:
            cv2.destroyAllWindows()
        report['stopped_by_user'] = user_stopped
        report['completed'] = report.get('measured_frames', 0) > 1 and 'error' not in report
        save_json(out / 'report.json', report)
    print(f'Depth receive FPS: {report.get("measured_receive_fps", 0):.2f}', flush=True)
    if 'error' in report:
        print('Depth error:', report['error'], flush=True)
    print(f'Report: {out / "report.json"}', flush=True)
    return 0 if report['completed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', type=robot_address, default='192.168.1.10')
    parser.add_argument('--seconds', type=int, choices=range(1, 601), default=120, metavar='1..600')
    parser.add_argument('--no-preview', action='store_true')
    parser.add_argument('--state-report', type=Path, help='Saved read-state report; default: newest completed report')
    parser.add_argument('--near', type=float, default=0.15, help='Preview lower distance in meters; raw data unchanged')
    parser.add_argument('--far', type=float, default=1.5, help='Preview upper distance in meters; raw data unchanged')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true', help='Check components without connecting to the robot')
    args = parser.parse_args()
    if not np.isfinite(args.near) or not np.isfinite(args.far) or not 0 <= args.near < args.far:
        parser.error('Require finite 0 <= near < far.')
    if args.check:
        Gst, _ = load_gstreamer()
        print(Gst.version_string(), '| rtspsrc, rtpgstdepay, appsink: available')
        return 0
    return capture(args)


if __name__ == '__main__':
    raise SystemExit(main())
