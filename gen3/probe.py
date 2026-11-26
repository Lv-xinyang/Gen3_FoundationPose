"""Read-only Gen3 web/API/RTSP connectivity probe (Python standard library only)."""
import argparse
import datetime as dt
import ipaddress
import json
from pathlib import Path
import re
import socket
import time
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 128 * 1024


def robot_address(value):
    address = ipaddress.ip_address(value)
    if address.version != 4 or not address.is_private or address.is_unspecified or address.is_multicast:
        raise argparse.ArgumentTypeError('Use the robot private IPv4 address.')
    return str(address)


def output_directory(path=None, prefix='probe'):
    path = Path(path) if path else ROOT / 'upstream' / 'debug' / f'gen3-{prefix}-{time.time_ns()}'
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def read_rtsp_response(stream):
    packet = bytearray()
    while b'\r\n\r\n' not in packet:
        chunk = stream.recv(8192)
        if not chunk:
            raise RuntimeError('RTSP connection closed before headers.')
        packet.extend(chunk)
        if len(packet) > LIMIT:
            raise ValueError('RTSP response exceeds size limit.')
    raw_headers, body = bytes(packet).split(b'\r\n\r\n', 1)
    lines = raw_headers.decode('iso-8859-1').split('\r\n')
    match = re.fullmatch(r'RTSP/\d\.\d (\d{3})(?: .*)?', lines[0])
    if not match:
        raise ValueError('Invalid RTSP status line.')
    headers = dict(line.split(':', 1) for line in lines[1:] if ':' in line)
    headers = {key.lower().strip(): value.strip() for key, value in headers.items()}
    length = int(headers.get('content-length', '0'))
    if not 0 <= length <= LIMIT - len(raw_headers) - 4:
        raise ValueError('Invalid RTSP content length.')
    while len(body) < length:
        chunk = stream.recv(min(8192, length - len(body)))
        if not chunk:
            raise RuntimeError('RTSP connection closed before body.')
        body += chunk
    return int(match[1]), headers, body[:length].decode('utf-8', errors='replace')


def describe_stream(ip, name, timeout=4):
    with socket.create_connection((ip, 554), timeout=timeout) as stream:
        source = stream.getsockname()[0]
        request = (f'DESCRIBE rtsp://{ip}/{name} RTSP/1.0\r\n'
                   'CSeq: 1\r\nAccept: application/sdp\r\nUser-Agent: Gen3ReadOnlyProbe/1\r\n\r\n')
        stream.sendall(request.encode('ascii'))
        status, headers, sdp = read_rtsp_response(stream)
    return dict(status=status, local_address=source, content_type=headers.get('content-type'), sdp=sdp)


def probe(ip):
    report = dict(robot_ip=ip, host_time_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  scope='HTTP GET, TCP connect, RTSP DESCRIBE only; no login, PLAY, configuration or motion', checks={})
    checks = report['checks']
    try:
        opener = build_opener(ProxyHandler({}))
        with opener.open(f'http://{ip}/', timeout=4) as response:
            body = response.read(LIMIT).decode('utf-8', errors='replace')
            title = re.search(r'<title[^>]*>(.*?)</title>', body, flags=re.I | re.S)
            checks['web'] = dict(status=response.status, title=title[1] if title else None,
                                 kinova_identified=bool(re.search(r'kinova|kortex', body, re.I)))
    except Exception as exc:
        checks['web'] = dict(error=str(exc))
    try:
        with socket.create_connection((ip, 10000), timeout=4) as stream:
            checks['api_tcp'] = dict(reachable=True, local_address=stream.getsockname()[0],
                                     authenticated=False)
    except Exception as exc:
        checks['api_tcp'] = dict(reachable=False, error=str(exc))
    for sensor in ('color', 'depth'):
        try:
            checks[sensor] = describe_stream(ip, sensor)
        except Exception as exc:
            checks[sensor] = dict(error=str(exc))
    report['passed'] = (checks['web'].get('kinova_identified', False)
                        and checks['api_tcp'].get('reachable', False)
                        and all(checks[sensor].get('status') == 200 for sensor in ('color', 'depth')))
    report['limitations'] = ['Stream descriptions do not prove frame delivery, RGB-D alignment, or synchronization.',
                             'TCP availability does not prove authenticated SDK compatibility.']
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', type=robot_address, default='192.168.1.10')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    out = output_directory(args.output)
    report = probe(args.ip)
    save_json(out / 'report.json', report)
    for name, result in report['checks'].items():
        print(f'{name}: {json.dumps(result, ensure_ascii=False)}', flush=True)
    print(f'Report: {out / "report.json"}', flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
