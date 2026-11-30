"""Gen3 RGB-D registration preview and loopback adapter for static pose experiments.

demo1 baseline pairing policy (unchanged from the original design):
- a pair needs strictly increasing colour/depth frame ids, both readers past
  warmup, the older frame at most ``--max-age-ms`` (500 ms) old, and the two host
  receive times at most ``--max-skew-ms`` (50 ms) apart;
- each request waits 18 s for the first pair and 5 s afterwards, then raises
  TimeoutError. Measured skew on this robot is 5-38 ms and pairing runs at ~27 Hz.
"""
import argparse
from collections import deque
import datetime as dt
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse
import uuid

from camera import ColorReader, READ_TIMEOUT_MS, cv2, write_png
import numpy as np
from depth import DepthReader, calibration_snapshot, preview_image
from alignment import DepthToColor
from probe import ROOT, output_directory, robot_address, save_json

sys.path.insert(0, str(ROOT / 'upstream'))
from rgbd_stream import encode_frame

WINDOW = 'Gen3 aligned RGB-D | S save | Q exit'


def alignment_overlay(rgb, depth):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    valid = depth > 0
    edge = np.zeros(depth.shape, bool)
    edge[:, 1:] |= valid[:, 1:] & valid[:, :-1] & (np.abs(np.diff(depth, axis=1)) > .008)
    edge[1:, :] |= valid[1:, :] & valid[:-1, :] & (np.abs(np.diff(depth, axis=0)) > .008)
    image[edge] = (255, 255, 0)
    return image


def accept_pair(color, depth, previous, now_ns, max_skew_ms, max_age_ms):
    if color is None or depth is None:
        return False
    c, d = color[1], depth[1]
    if not c['measured_after_warmup'] or not d['measured_after_warmup']:
        return False
    ids = c['decoded_frame_index'], d['received_frame_index']
    if ids[0] <= previous[0] or ids[1] <= previous[1]:
        return False
    ct, dt_ns = c['host_receive_monotonic_ns'], d['host_receive_monotonic_ns']
    return (0 <= now_ns - min(ct, dt_ns) <= max_age_ms * 1e6
            and abs(ct - dt_ns) <= max_skew_ms * 1e6)


class Adapter:
    def __init__(self, args, out, snapshot):
        self.args, self.out = args, out
        self.geometry = DepthToColor(snapshot, args.min_depth, args.max_depth)
        self.color = self.depth = None
        self.cap = None
        self.count, self.previous = 0, (0, 0)

    def open(self):
        try:
            for name in ('color_stream', 'depth_stream'):
                (self.out / name).mkdir(exist_ok=True)
            self.cap = cv2.VideoCapture()
            if not self.cap.open(f'rtsp://{self.args.ip}/color', cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS,
                    cv2.CAP_PROP_N_THREADS, 1]):
                raise RuntimeError('Cannot open Gen3 color stream. Close other camera viewers.')
            self.color = ColorReader(self.cap, self.out / 'color_stream')
            self.depth = DepthReader(self.args.ip, self.out / 'depth_stream', list(self.geometry.depth_size))
            # The inherited diagnostics only need a rolling rate here, even for long serving sessions.
            self.color.measured_ns = deque(maxlen=300)
            self.color.measured_pts = deque(maxlen=300)
            self.depth.measured_ns = deque(maxlen=300)
            self.depth.pts = deque(maxlen=300)
            self.color.start()
            self.depth.start()
        except BaseException:
            self.close()
            raise

    def reopen(self):
        """Close and reopen both RTSP readers after a transient camera/network dropout."""
        self.close()
        self.color = self.depth = self.cap = None
        self.previous = (0, 0)
        self.open()

    def close(self):
        for worker in (self.color, self.depth):
            if worker is not None:
                worker.stop_event.set()
        for worker in (self.color, self.depth):
            if worker is not None and worker.ident is not None:
                worker.join(timeout=8)
                if worker.is_alive():
                    raise RuntimeError('A camera reader did not stop within its timeout.')
        if self.cap is not None and (self.color is None or self.color.ident is None):
            self.cap.release()

    def next(self, stop):
        deadline = time.monotonic() + (18 if self.count == 0 else 5)
        while not stop.is_set():
            for worker in (self.color, self.depth):
                if worker.error:
                    raise RuntimeError(worker.error)
                if not worker.is_alive():
                    raise RuntimeError('A camera reader unexpectedly stopped.')
            c, _, _ = self.color.current()
            d, _, _ = self.depth.current()
            now = time.monotonic_ns()
            if accept_pair(c, d, self.previous, now, self.args.max_skew_ms, self.args.max_age_ms):
                self.previous = c[1]['decoded_frame_index'], d[1]['received_frame_index']
                started = time.perf_counter()
                rgb = self.geometry.rectify_color(c[0])
                aligned = self.geometry.align(d[0])
                elapsed = time.perf_counter() - started
                source_ns = min(c[1]['host_receive_monotonic_ns'], d[1]['host_receive_monotonic_ns'])
                if time.monotonic_ns() - source_ns > self.args.max_age_ms * 1e6:
                    if time.monotonic() > deadline:
                        raise TimeoutError('RGB-D registration is slower than the freshness limit.')
                    continue
                self.count += 1
                metadata = {'frame': self.count, 'color': c[1], 'depth': d[1],
                            'older_host_receive_ns': source_ns,
                            'receive_skew_ms': abs(c[1]['host_receive_monotonic_ns'] - d[1]['host_receive_monotonic_ns']) / 1e6,
                            'registration_ms': elapsed * 1000,
                            'aligned_nonzero_fraction': float(np.count_nonzero(aligned) / aligned.size),
                            'pairing': 'host_receive_times_only', 'exposure_synchronized': False}
                frame = (str(self.count), rgb, aligned, self.geometry.kc.astype(np.float32), None)
                return {'frame': frame, 'metadata': metadata, 'color_raw_bgr': c[0], 'depth_raw': d[0]}
            if time.monotonic() > deadline:
                raise TimeoutError('No fresh RGB-D pair within receive-time tolerance; see stream logs.')
            stop.wait(.002)
        return None


def save_sample(out, name, packet, scale, near, far):
    folder = out / name
    folder.mkdir(exist_ok=False)
    _, rgb, depth, k, _ = packet['frame']
    write_png(folder / 'color_raw.png', packet['color_raw_bgr'])
    write_png(folder / 'rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    write_png(folder / 'depth_raw.png', packet['depth_raw'])
    np.save(folder / 'depth_aligned_m.npy', depth, allow_pickle=False)
    write_png(folder / 'depth_valid.png', (depth > 0).astype(np.uint8) * 255)
    write_png(folder / 'depth_preview.png', preview_image(depth, 1., near, far))
    write_png(folder / 'alignment_overlay.png', alignment_overlay(rgb, depth))
    np.savetxt(folder / 'cam_K.txt', k)
    # Numeric archive can be loaded in the inference environment without GStreamer.
    np.savez_compressed(folder / 'input.npz', rgb=rgb, depth_m=depth, K=k)
    save_json(folder / 'metadata.json', {**packet['metadata'], 'raw_depth_unit_m': scale})
    return str(folder.resolve())


def run(args):
    out = output_directory(args.output, prefix='rgbd')
    stop, condition = threading.Event(), threading.Condition()
    state = {'packet': None, 'error': None}
    http_stats = dict(connections=0, frame_requests=0, frames_sent=0, write_errors=0,
                      last_request_ns=None, last_sent_ns=None)
    session = uuid.uuid4().hex
    stream_id = uuid.uuid4().hex  # Timing identity, separate from the shutdown token.
    report = {'completed': False, 'robot_ip': args.ip, 'host_time_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'scope': 'Camera RGB-D only. Static validation; no robot control.', 'saved_samples': [],
              'max_receive_skew_ms': args.max_skew_ms, 'max_frame_age_ms': args.max_age_ms,
              'depth_range_m': [args.min_depth, args.max_depth], 'preview_range_m': [args.near, args.far],
              'limitations': ['Receive-time pairing is not camera exposure synchronization.',
                             'Keep camera and object stationary for this first validation.',
                             'Calibration is from the recorded state report; rerun read-state after camera configuration changes.',
                             'Resampling depth footprints adds no new sensor detail; missing pixels stay zero.',
                             'No hand-eye transform, base-frame pose or robot command is produced.']}
    save_json(out / 'report.json', report)
    print(f'Output folder: {out}', flush=True)
    server = adapter = worker = serving = None
    started = None
    accepted_ns, skews, alignment_ms = deque(maxlen=300), [], []

    def fresh(packet):
        return packet is not None and time.monotonic_ns() - packet['metadata']['older_host_receive_ns'] <= args.max_age_ms * 1e6

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        disable_nagle_algorithm = True

        def setup(self):
            super().setup()
            with condition:
                http_stats['connections'] += 1

        def do_GET(self):
            path = urlparse(self.path)
            if path.path == '/health':
                with condition:
                    ready = not stop.is_set() and state['error'] is None and fresh(state['packet'])
                data = json.dumps({'ready': ready, 'session': session, 'static_validation': True}).encode()
                self.send_response(200 if ready else 503)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Content-Type', 'application/json')
                self.end_headers(); self.wfile.write(data)
                return
            if path.path != '/frame':
                self.send_error(404); return
            with condition:
                http_stats['frame_requests'] += 1
                http_stats['last_request_ns'] = time.monotonic_ns()
            try:
                after = int(parse_qs(path.query).get('after', ['-1'])[0])
            except ValueError:
                self.send_error(400); return
            with condition:
                condition.wait_for(lambda: stop.is_set() or state['error'] is not None
                                   or (fresh(state['packet']) and state['packet']['metadata']['frame'] > after), timeout=10)
                packet = state['packet']
                usable = not stop.is_set() and state['error'] is None and fresh(packet) and packet['metadata']['frame'] > after
            if not usable:
                self.send_error(503, 'No fresh Gen3 RGB-D frame'); return
            data = encode_frame(packet['frame'], metadata={**packet['metadata'],
                                'source_session': stream_id, 'clock': 'host_monotonic'})
            try:
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers(); self.wfile.write(data)
                with condition:
                    http_stats['frames_sent'] += 1
                    http_stats['last_sent_ns'] = time.monotonic_ns()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True
                with condition:
                    http_stats['write_errors'] += 1

        def do_POST(self):
            if self.path != '/shutdown' or self.headers.get('X-Gen3-Session') != session:
                self.send_error(403); return
            self.send_response(204); self.send_header('Content-Length', '0'); self.end_headers()
            stop.set()
            with condition:
                condition.notify_all()

        def log_message(self, *args):
            pass

    def acquire():
        consecutive_reconnects = 0
        max_reconnects = 5
        try:
            with (out / 'pairs.jsonl').open('w', encoding='utf-8') as log:
                while not stop.is_set():
                    try:
                        packet = adapter.next(stop)
                    except (RuntimeError, TimeoutError) as exc:
                        if not args.serve or stop.is_set() or consecutive_reconnects >= max_reconnects:
                            raise
                        consecutive_reconnects += 1
                        # Clear live packet so HTTP /frame returns 503 (never publishes stale frames)
                        with condition:
                            state['packet'] = None
                            condition.notify_all()
                        print(f'RGB-D transient drop ({type(exc).__name__}: {exc}); '
                              f'reconnecting RTSP ({consecutive_reconnects}/{max_reconnects})...', flush=True)
                        if stop.wait(0.5):
                            break
                        adapter.reopen()
                        continue
                    if packet is None:
                        break
                    consecutive_reconnects = 0
                    entry = packet['metadata']
                    accepted_ns.append(time.monotonic_ns())
                    # Bounded statistics; full timing records are written sequentially.
                    skews.append(entry['receive_skew_ms']); alignment_ms.append(entry['registration_ms'])
                    if len(skews) > 3000:
                        del skews[:1500]; del alignment_ms[:1500]
                    log.write(json.dumps(entry) + '\n')
                    if entry['frame'] % 30 == 0:
                        log.flush()
                    with condition:
                        state['packet'] = packet
                        condition.notify_all()
        except Exception as exc:
            with condition:
                state['error'] = f'{type(exc).__name__}: {exc}'
                condition.notify_all()
            stop.set()

    try:
        snapshot = calibration_snapshot(args.state_report, args.ip)
        save_json(out / 'calibration_snapshot.json', snapshot)
        report['calibration_source'] = snapshot['source_report']
        report['calibration_observed_at'] = snapshot['host_time_utc']
        adapter = Adapter(args, out, snapshot)
        if args.serve:
            server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
            server.daemon_threads = True
            serving = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .1}, daemon=True)
            serving.start()
        adapter.open()
        worker = threading.Thread(target=acquire, daemon=True)
        worker.start()
        print('Keep robot and object stationary. Pairing uses host receive times, not verified exposure times.', flush=True)
        print(f'Calibration: {snapshot["source_report"]}', flush=True)
        if not args.no_preview:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1100, 430)
        last_progress, last_save = time.monotonic(), float('-inf')
        while not stop.is_set():
            with condition:
                packet, error = state['packet'], state['error']
            if error:
                raise RuntimeError(error)
            if packet is None:
                stop.wait(.01); continue
            if started is None:
                started = time.monotonic()
                report['saved_samples'].append(save_sample(out, 'first', packet, snapshot['depth_unit_m'], args.near, args.far))
                if server:
                    url = f'http://127.0.0.1:{server.server_address[1]}'
                    report['stream_url'] = url
                    save_json(out / 'ready.json', {'url': url, 'session': session, 'pid': os.getpid(), 'static_validation': True})
                    print(f'Gen3 aligned RGB-D ready: {url}', flush=True)
            if not args.no_preview:
                _, rgb, depth, _, _ = packet['frame']
                left = alignment_overlay(rgb, depth)
                right = preview_image(depth, 1., args.near, args.far)
                view = np.concatenate((left, right), axis=1)
                view = cv2.copyMakeBorder(view, 52, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(view, 'STATIC RGB-D | cyan: depth edges | S: save | Q: exit', (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
                label = (f'Receive skew {packet["metadata"]["receive_skew_ms"]:.1f} ms (not exposure sync) | '
                         f'depth colors {args.near:.2f}..{args.far:.2f} m') if fresh(packet) else 'WAITING FOR FRESH RGB-D'
                cv2.putText(view, label, (10, 43), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1)
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(1) & 255
                if key in (27, ord('q'), ord('Q')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord('s'), ord('S')) and fresh(packet) and time.monotonic() - last_save > 1:
                    name = f'sample_{packet["metadata"]["frame"]:06d}_{time.time_ns()}'
                    report['saved_samples'].append(save_sample(out, name, packet, snapshot['depth_unit_m'], args.near, args.far))
                    last_save = time.monotonic()
                    print('Saved:', report['saved_samples'][-1], flush=True)
            else:
                stop.wait(.01)
            if time.monotonic() - last_progress >= 5:
                print(f'RGB-D pairs: {adapter.count}; registration {packet["metadata"]["registration_ms"]:.1f} ms; '
                      f'valid depth {packet["metadata"]["aligned_nonzero_fraction"]:.1%}', flush=True)
                last_progress = time.monotonic()
            if args.seconds and time.monotonic() - started >= args.seconds:
                break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        stop.set()
        with condition:
            condition.notify_all()
        if worker:
            worker.join(timeout=20)
            if worker.is_alive():
                report['error'] = 'RGB-D adapter worker did not stop.'
        if adapter:
            try:
                adapter.close()
            except Exception as exc:
                report['error'] = str(exc)
        if server:
            server.shutdown(); server.server_close()
        if not args.no_preview:
            cv2.destroyAllWindows()
        if state['error']:
            report['error'] = state['error']
        if state['packet'] is not None:
            try:
                report['saved_samples'].append(save_sample(out, 'last', state['packet'], snapshot['depth_unit_m'], args.near, args.far))
            except Exception as exc:
                report['error'] = f'Cannot save final sample: {exc}'
        times = list(accepted_ns)
        report.update(pairs=adapter.count if adapter else 0,
                      recent_pair_fps=(len(times) - 1) * 1e9 / (times[-1] - times[0]) if len(times) > 1 else 0,
                      registration_ms_median=float(np.median(alignment_ms)) if alignment_ms else None,
                      receive_skew_ms_max=max(skews) if skews else None)
        with condition:
            report['http_transport'] = dict(http_stats)
        report['completed'] = report['pairs'] > 0 and 'error' not in report
        save_json(out / 'report.json', report)
    if report.get('error'):
        print('RGB-D error:', report['error'], flush=True)
    print(f'Report: {out / "report.json"}', flush=True)
    return 0 if report['completed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', type=robot_address, default='192.168.1.10')
    parser.add_argument('--state-report', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seconds', type=int, default=120, help='0 runs until stopped')
    parser.add_argument('--no-preview', action='store_true')
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--port', type=int, default=8766, help='Loopback port; 0 chooses a free port')
    parser.add_argument('--min-depth', type=float, default=.1)
    parser.add_argument('--max-depth', type=float, default=3.)
    parser.add_argument('--near', type=float, default=.45, help='Preview range lower bound only')
    parser.add_argument('--far', type=float, default=.75, help='Preview range upper bound only')
    parser.add_argument('--max-skew-ms', type=float, default=50, help='Receive-time pairing tolerance; not exposure sync')
    parser.add_argument('--max-age-ms', type=float, default=500, help='Reject stale received images')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535 or not 0 <= args.seconds <= 86400:
        parser.error('Invalid port or duration.')
    if (not np.isfinite([args.near, args.far, args.max_skew_ms, args.max_age_ms]).all()
            or not 0 <= args.near < args.far or not 0 < args.max_skew_ms <= args.max_age_ms):
        parser.error('Invalid preview range or freshness limits.')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
