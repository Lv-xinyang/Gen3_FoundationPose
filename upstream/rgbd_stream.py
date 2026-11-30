"""Bounded RGB-D packet format and local HTTP client; never deserialize pickle."""
import json
import struct
import time
import logging
import math
from http.client import HTTPConnection, HTTPException
from urllib.parse import urlparse
import numpy as np

PREFIX = struct.Struct('<4sIII')
MAX_PACKET = 64 * 1024 * 1024


class SourceFrameId(str):
    """String-compatible ID retaining source timing through the five-item frame API."""
    def __new__(cls, value, source_metadata=None):
        obj = super().__new__(cls, value)
        obj.source_metadata = source_metadata
        return obj


def encode_frame(frame, metadata=None):
    frame_id, rgb, depth, k, _ = frame
    header = json.dumps(dict(frame=str(frame_id), shape=list(rgb.shape), K=np.asarray(k).tolist(),
                             source_metadata=metadata), allow_nan=False).encode()
    color = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    z = np.ascontiguousarray(depth, dtype='<f4').tobytes()
    return PREFIX.pack(b'FPD1', len(header), len(color), len(z)) + header + color + z


def decode_frame(packet):
    if not PREFIX.size <= len(packet) <= MAX_PACKET:
        raise ValueError('Invalid RGB-D packet length.')
    magic, nh, nc, nd = PREFIX.unpack_from(packet)
    if magic != b'FPD1' or nh > 65536 or PREFIX.size + nh + nc + nd != len(packet):
        raise ValueError('Invalid RGB-D packet header.')
    offset = PREFIX.size
    header = json.loads(packet[offset:offset+nh])
    shape = header['shape']
    if (len(shape) != 3 or any(type(v) is not int for v in shape)
            or not 0 < shape[0] <= 2160 or not 0 < shape[1] <= 3840 or shape[2] != 3):
        raise ValueError('Invalid RGB-D image shape.')
    h, w, _ = shape
    if nc != h*w*3 or nd != h*w*4:
        raise ValueError('RGB-D payload size does not match its shape.')
    offset += nh
    rgb = np.frombuffer(packet, dtype=np.uint8, count=nc, offset=offset).reshape(h, w, 3).copy()
    depth = np.frombuffer(packet, dtype='<f4', count=h*w, offset=offset+nc).reshape(h, w).copy()
    k = np.asarray(header['K'], dtype=np.float32)
    metadata = header.get('source_metadata')
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError('Invalid source metadata.')
    return SourceFrameId(str(header['frame']), metadata), rgb, depth, k, None


class StreamUnavailableError(RuntimeError):
    """Local capture transport failed; the robot consumes no replacement pose."""


def stream_frames(url, *, timeout=2., attempts=None, reconnect_timeout_s=10.0,
                  sleep=time.sleep, clock=time.monotonic):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Stream timeout must be positive.')
    if attempts is not None and (type(attempts) is not int or attempts < 1):
        raise ValueError('Stream attempt count must be a positive integer.')
    if not math.isfinite(reconnect_timeout_s) or reconnect_timeout_s < 0:
        raise ValueError('reconnect_timeout_s must be finite and nonnegative.')
    parsed = urlparse(url)
    if parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('The camera stream must use HTTP on this computer (loopback).')
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Camera stream URL must not contain credentials, query or fragment.')
    # HTTPConnection bypasses proxy settings and reuses the same loopback TCP
    # connection. Bounded exponential backoff rides out transient RTSP reconnects
    # without crashing the vision process or publishing stale frames.
    endpoint = parsed.path.rstrip('/') + '/frame?after='
    connection = HTTPConnection(parsed.hostname, parsed.port, timeout=timeout)
    after = '-1'
    last_session = None
    try:
        while True:
            attempt = 0
            first_error_s = None
            backoff = 0.05
            while True:
                attempt += 1
                try:
                    connection.request('GET', endpoint + after)
                    response = connection.getresponse()
                    if response.status == 503:
                        response.read()
                        response.close()
                        raise ConnectionError('Camera server has no fresh RGB-D frame (HTTP 503).')
                    if response.status != 200:
                        raise ValueError(f'Camera server returned HTTP {response.status}.')
                    length = int(response.getheader('Content-Length', '-1'))
                    if not PREFIX.size <= length <= MAX_PACKET:
                        raise ValueError('Invalid RGB-D HTTP Content-Length.')
                    packet = response.read(length)
                    if len(packet) != length:
                        raise ConnectionError('Camera response was truncated.')
                    response.close()
                    break
                except (OSError, HTTPException) as exc:
                    connection.close()
                    now = clock()
                    if first_error_s is None:
                        first_error_s = now
                    exhausted = (
                        (attempts is not None and attempt >= attempts)
                        or (attempts is None and (now - first_error_s) >= reconnect_timeout_s)
                    )
                    if exhausted:
                        raise StreamUnavailableError(
                            f'Local RGB-D service {parsed.hostname}:{parsed.port or 80} unavailable '
                            f'after {attempt} attempts ({now - first_error_s:.1f}s); last frame={after}; '
                            f'cause={type(exc).__name__}. Check input.log.') from exc
                    logging.warning('Local RGB-D transport interrupted (%s); retry #%d (backoff %.2fs); '
                                    'no replacement frame is published.', type(exc).__name__, attempt, backoff)
                    sleep(backoff)
                    backoff = min(0.5, backoff * 1.8)
            frame = decode_frame(packet)
            if not frame[0].isdigit():
                raise ValueError('Stream frame IDs must be nonnegative integers.')
            meta = getattr(frame[0], 'source_metadata', None)
            cur_session = meta.get('source_session') if isinstance(meta, dict) else None
            session_changed = last_session is not None and cur_session is not None and cur_session != last_session
            if not session_changed and int(frame[0]) <= int(after):
                raise RuntimeError('Camera stream frame IDs stopped advancing.')
            after = frame[0]
            if cur_session is not None:
                last_session = cur_session
            yield frame
    finally:
        connection.close()
