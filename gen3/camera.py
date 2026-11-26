"""Preview and measure Gen3 COLOR RTSP only; no Kortex control connection.

demo1 baseline (verified 2026-11-26): the RTSP transport is forced to UDP because
this robot drops an interleaved TCP session at ~37 s. Measured 27.3 FPS at
640x480; that is the stream's own rate, not a host limitation.
"""
import argparse
from collections import deque
import datetime as dt
import json
import math
import os
from pathlib import Path
import threading
import time
import zlib

from platform_io import launcher_hint

# Set before importing OpenCV. This affects this process only.
# The robot drops an interleaved TCP RTSP session after ~35 s (measured on both
# colour and depth), so prefer UDP on this direct wired segment.
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;udp'
try:
    import cv2
except ImportError:
    raise SystemExit(f'Camera dependencies missing. Install them with: {launcher_hint("setup-camera")}')

from probe import output_directory, robot_address, save_json

WINDOW = 'Gen3 color | S: save raw image | Q / Esc: exit'
WARMUP_SECONDS = 2.0
READ_TIMEOUT_MS = 4000


def write_png(path, frame):
    ok, encoded = cv2.imencode('.png', frame)
    if not ok:
        raise RuntimeError('Could not encode the camera image.')
    encoded.tofile(str(path))


def receive_rate(timestamps):
    if len(timestamps) < 2 or timestamps[-1] <= timestamps[0]:
        return 0.0
    return (len(timestamps) - 1) * 1e9 / (timestamps[-1] - timestamps[0])


class ColorReader(threading.Thread):
    """Drain the stream independently of display; retain just the latest image."""
    def __init__(self, cap, out):
        super().__init__(daemon=True)
        self.cap, self.out = cap, out
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.error = None
        self.count = 0
        self.measured_ns = []
        self.recent_ns = deque(maxlen=60)
        self.measured_pts = []
        self.identical_adjacent_images = 0
        self.previous_crc = None
        self.size = None

    def run(self):
        first_ns = None
        try:
            with (self.out / 'frames.jsonl').open('w', encoding='utf-8') as log:
                while not self.stop_event.is_set():
                    ok, frame = self.cap.read()
                    now = time.monotonic_ns()
                    if not ok or frame is None:
                        if not self.stop_event.is_set():
                            raise RuntimeError('Color stream stopped or read timed out. Check the cable and other camera viewers.')
                        break
                    if frame.ndim != 3 or frame.shape[2] != 3 or str(frame.dtype) != 'uint8':
                        raise RuntimeError('Unexpected decoded color image format.')
                    shape = [frame.shape[1], frame.shape[0]]
                    if self.size is not None and shape != self.size:
                        raise RuntimeError('Stream resolution changed during capture.')
                    self.size = shape
                    if first_ns is None:
                        first_ns = now
                    measured = (now - first_ns) / 1e9 >= WARMUP_SECONDS
                    pts = self.cap.get(cv2.CAP_PROP_PTS)
                    # FFmpeg AV_NOPTS_VALUE can be returned as a finite double.
                    pts = pts if math.isfinite(pts) and pts != float(-(1 << 63)) else None
                    crc = zlib.crc32(frame)
                    self.count += 1
                    entry = {'decoded_frame_index': self.count, 'host_receive_monotonic_ns': now,
                             'stream_pts_in_fps_time_base': pts, 'measured_after_warmup': measured,
                             'image_crc32': f'{crc:08x}', 'width': shape[0], 'height': shape[1]}
                    log.write(json.dumps(entry) + '\n')
                    if self.count % 30 == 0:
                        log.flush()
                    with self.lock:
                        if measured:
                            self.measured_ns.append(now)
                            self.recent_ns.append(now)
                            self.measured_pts.append(pts)
                            if self.previous_crc == crc:
                                self.identical_adjacent_images += 1
                            self.previous_crc = crc
                        self.latest = (frame, entry)
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
        finally:
            self.cap.release()

    def current(self):
        with self.lock:
            return self.latest, receive_rate(self.recent_ns), self.measured_ns[0] if self.measured_ns else None


def capture(args):
    out = output_directory(args.output, prefix='color')
    report = {'robot_ip': args.ip, 'source': f'rtsp://{args.ip}/color',
              'host_time': dt.datetime.now(dt.timezone.utc).isoformat(), 'opencv_version': cv2.__version__,
              'scope': 'Color RTSP receive only; no robot control, settings, focus or depth commands.',
              'requested_measurement_seconds': args.seconds, 'warmup_seconds': WARMUP_SECONDS,
              'completed': False, 'saved_images': [],
              'limitations': [
                  'Host receive times are not camera exposure times; end-to-end latency is not measured.',
                  'Measured receive FPS does not establish synchronized RGB-D or pose tracking FPS.',
                  'An identical image hash is not sufficient to prove a repeated sensor frame.',
                  'Only the color stream is captured; depth and alignment are not implemented here.']}
    save_json(out / 'report.json', report)
    print(f'Output folder: {out}', flush=True)
    print('Opening COLOR RTSP. No robot motion commands are sent.', flush=True)
    cap = cv2.VideoCapture()
    reader = None
    user_stopped = False
    try:
        if not cap.open(report['source'], cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS,
            cv2.CAP_PROP_N_THREADS, 1,
        ]):
            raise RuntimeError('Cannot open color RTSP. Close other camera previews and check robot connectivity.')
        report['backend'] = cap.getBackendName()
        reported_fps = cap.get(cv2.CAP_PROP_FPS)
        report['stream_reported_fps'] = reported_fps if math.isfinite(reported_fps) else None
        reader = ColorReader(cap, out)
        reader.start()
        if not args.no_preview:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 640, 480)
            print('Keep the robot stationary. S saves an original PNG; Q/Esc closes the preview.', flush=True)
        started = last_progress = time.monotonic()
        first_saved = False
        while True:
            if reader.error:
                raise RuntimeError(reader.error)
            packet, fps, measurement_start_ns = reader.current()
            if packet is None:
                if not reader.is_alive() or time.monotonic() - started > 10:
                    raise RuntimeError('No decoded color frame received.')
                time.sleep(0.01)
                continue
            frame, entry = packet
            age = (time.monotonic_ns() - entry['host_receive_monotonic_ns']) / 1e9
            if entry['measured_after_warmup'] and not first_saved:
                write_png(out / 'first_color.png', frame)
                report['saved_images'].append({'file': 'first_color.png', **entry})
                first_saved = True
            if not args.no_preview:
                display = frame.copy()
                if age > 0.5:
                    label, color = f'NO RECENT FRAME ({age:.1f}s)', (0, 0, 255)
                elif not entry['measured_after_warmup']:
                    label, color = 'Warming up...', (0, 220, 255)
                else:
                    label, color = f'{frame.shape[1]}x{frame.shape[0]} | receive {fps:.1f} FPS | S save / Q exit', (0, 255, 0)
                cv2.rectangle(display, (0, 0), (display.shape[1], 30), (0, 0, 0), -1)
                cv2.putText(display, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    user_stopped = True
                    break
                if key in (ord('s'), ord('S')):
                    name = f'color_{entry["decoded_frame_index"]:06d}_{time.time_ns()}.png'
                    write_png(out / name, frame)
                    report['saved_images'].append({'file': name, **entry})
                    print(f'Saved original image: {out / name}', flush=True)
            else:
                time.sleep(0.005)
            if time.monotonic() - last_progress >= 5:
                print(f'Receiving {frame.shape[1]}x{frame.shape[0]} color: {fps:.1f} FPS', flush=True)
                last_progress = time.monotonic()
            if measurement_start_ns and (time.monotonic_ns() - measurement_start_ns) / 1e9 >= args.seconds:
                break
    except KeyboardInterrupt:
        user_stopped = True
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if reader is not None:
            reader.stop_event.set()
            reader.join(timeout=READ_TIMEOUT_MS / 1000 + 2)
            if reader.is_alive():
                report['error'] = 'Capture worker did not exit within its read timeout.'
            else:
                report['decoded_frames_including_warmup'] = reader.count
                report['measured_frames'] = len(reader.measured_ns)
                report['measured_receive_fps'] = receive_rate(reader.measured_ns)
                report['actual_resolution'] = reader.size
                report['identical_adjacent_image_count'] = reader.identical_adjacent_images
                times = reader.measured_ns
                report['measurement_span_seconds'] = (times[-1] - times[0]) / 1e9 if len(times) > 1 else 0
                gaps = [(b - a) / 1e6 for a, b in zip(times, times[1:])]
                report['largest_receive_gap_ms'] = max(gaps) if gaps else None
                pts = reader.measured_pts
                usable_pts = len(pts) > 1 and all(p is not None for p in pts) and max(pts) > min(pts)
                report['pts_advancing_observed'] = usable_pts
                report['non_increasing_pts_count'] = sum(b <= a for a, b in zip(pts, pts[1:])) if usable_pts else None
                packet, _, _ = reader.current()
                if packet:
                    frame, entry = packet
                    try:
                        write_png(out / 'last_color.png', frame)
                        report['saved_images'].append({'file': 'last_color.png', **entry})
                    except Exception as exc:
                        report['error'] = f'Image save failed: {exc}'
                if reader.error:
                    report['error'] = reader.error
        else:
            cap.release()
        if not args.no_preview:
            cv2.destroyAllWindows()
        report['stopped_by_user'] = user_stopped
        report['completed'] = report.get('measured_frames', 0) > 1 and 'error' not in report
        save_json(out / 'report.json', report)
    print(f'Measured receive FPS: {report.get("measured_receive_fps", 0):.2f}', flush=True)
    if 'error' in report:
        print('Camera error:', report['error'], flush=True)
    print(f'Report: {out / "report.json"}', flush=True)
    return 0 if report['completed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', type=robot_address, default='192.168.1.10')
    parser.add_argument('--seconds', type=int, choices=range(1, 601), default=120, metavar='1..600',
                        help='Measurement duration after a two-second warmup (default: 120 seconds)')
    parser.add_argument('--no-preview', action='store_true', help='Measure and save images without opening a window')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    return capture(args)


if __name__ == '__main__':
    raise SystemExit(main())
