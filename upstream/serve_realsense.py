"""Capture D455 on Windows and serve the latest aligned RGB-D on loopback only."""
import argparse
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from urllib.parse import parse_qs, urlparse

from rgbd_stream import encode_frame
from run_portable import realsense_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--serial')
    parser.add_argument('--min-depth', type=float, default=.1)
    parser.add_argument('--max-depth', type=float, default=3.)
    args = parser.parse_args()
    if not (math.isfinite(args.min_depth) and math.isfinite(args.max_depth)
            and 0 <= args.min_depth < args.max_depth):
        parser.error('Depth limits must satisfy 0 <= min-depth < max-depth and be finite.')
    condition = threading.Condition()
    state = dict(frame=None, error=None)
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        disable_nagle_algorithm = True

        def do_GET(self):
            path = urlparse(self.path)
            if path.path == '/health':
                with condition:
                    ready = state['frame'] is not None and state['error'] is None
                self.send_response(200 if ready else 503)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            if path.path != '/frame':
                self.send_error(404)
                return
            try:
                after = int(parse_qs(path.query).get('after', ['-1'])[0])
            except ValueError:
                self.send_error(400)
                return
            with condition:
                condition.wait_for(lambda: state['error'] is not None or stop.is_set()
                                   or (state['frame'] is not None and int(state['frame'][0]) > after), timeout=15)
                frame = state['frame']
                failed = state['error'] is not None
            if failed or frame is None or int(frame[0]) <= after:
                self.send_error(503, 'No fresh camera frame available; check the camera server log.')
                return
            packet = encode_frame(frame)
            try:
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(packet)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(packet)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    def capture():
        frames = realsense_frames(args)
        try:
            for frame in frames:
                if stop.is_set():
                    break
                # Keep capture alive when the scene temporarily has no depth;
                # the inference consumer validates the frame it actually uses.
                with condition:
                    first = state['frame'] is None
                    state['frame'] = frame
                    condition.notify_all()
                if first:
                    print('D455 RGB-D stream ready on 127.0.0.1:' + str(args.port), flush=True)
        except Exception as exc:
            print('Camera error:', exc, flush=True)
            with condition:
                state['error'] = exc
                condition.notify_all()
        finally:
            frames.close()

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    worker = threading.Thread(target=capture, daemon=True)
    worker.start()
    try:
        server.serve_forever(poll_interval=.1)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        with condition:
            condition.notify_all()
        server.server_close()
        worker.join(timeout=11)


if __name__ == '__main__':
    main()
