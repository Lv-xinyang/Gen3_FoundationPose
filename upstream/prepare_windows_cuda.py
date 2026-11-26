"""Install only the CUDA 12.6 build components needed by nvdiffrast locally.

Uses NVIDIA's redistributable archives and verifies their published SHA256.
Does not install a driver or change the system CUDA installation.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent / '.runtime-windows'
DEST = ROOT / 'cuda-12.6'
BASE = 'https://developer.download.nvidia.com/compute/cuda/redist/'
COMPONENTS = ('cuda_nvcc', 'cuda_cudart', 'cuda_cccl')
HEADER_COMPONENTS = ('libcublas', 'libcusparse', 'libcusolver')


class RemoteZip(io.RawIOBase):
    """Seekable HTTPS ranges, so header-only extraction skips multi-GB DLLs."""
    def __init__(self, url, open_url):
        self.url, self.position = url, 0
        self.open_url = open_url
        with self.open_url(urllib.request.Request(url, method='HEAD'), timeout=60) as response:
            self.size = int(response.headers['Content-Length'])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if self.position < 0:
            raise ValueError('Negative archive offset')
        return self.position

    def read(self, size=-1):
        start = self.position
        end = self.size if size < 0 else min(self.size, start + size)
        if end <= start:
            return b''
        request = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end-1}'})
        with self.open_url(request, timeout=120) as response:
            expected_range = f'bytes {start}-{end-1}/{self.size}'
            if response.status != 206 or response.headers.get('Content-Range') != expected_range:
                raise RuntimeError('NVIDIA server did not return the requested archive range')
            data = response.read()
        if len(data) != end - start:
            raise RuntimeError('Incomplete NVIDIA archive range')
        self.position = end
        return data


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direct-download', action='store_true', help='Bypass proxies for NVIDIA downloads.')
    args = parser.parse_args()
    open_url = urllib.request.urlopen
    if args.direct_download:
        open_url = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    downloads = ROOT / 'downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    with open_url(BASE + 'redistrib_12.6.3.json', timeout=120) as response:
        manifest = json.load(response)
    for name in COMPONENTS:
        entry = manifest[name]['windows-x86_64']
        archive = downloads / Path(entry['relative_path']).name
        expected = entry['sha256']
        marker = DEST / ('.' + name + '.sha256')
        if marker.is_file() and marker.read_text().strip() == expected:
            print(name + ': already installed', flush=True)
            continue
        if not archive.is_file() or checksum(archive) != expected:
            print(f'Downloading {name}: {int(entry["size"])/2**20:.1f} MiB', flush=True)
            with open_url(BASE + entry['relative_path'], timeout=300) as response:
                with archive.open('wb') as stream:
                    shutil.copyfileobj(response, stream)
        with archive.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise RuntimeError('SHA256 mismatch: ' + str(archive))
        # Merge the archives' bin/include/lib/nvvm trees under one CUDA_HOME.
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                parts = PurePosixPath(member.filename).parts[1:]
                if not parts or member.is_dir():
                    continue
                if '..' in parts or any(':' in part or '\\' in part for part in parts):
                    raise ValueError('Unexpected archive path')
                target = DEST.joinpath(*parts)
                target.resolve().relative_to(DEST.resolve())
                # Keep each component's license instead of overwriting it.
                if len(parts) == 1:
                    target = DEST / 'licenses' / name / parts[0]
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, target.open('wb') as stream:
                    shutil.copyfileobj(source, stream)
        marker.write_text(expected + '\n')
        print(name + ': verified and installed', flush=True)
    # ATen's CUDAContextLight.h includes the BLAS/sparse/solver public headers,
    # while PyTorch's Windows wheel already supplies the runtime DLLs.
    # zipfile checks each extracted entry's CRC. Whole-archive SHA256 applies
    # only to the three fully downloaded compiler archives above, not ranges.
    for name in HEADER_COMPONENTS:
        entry = manifest[name]['windows-x86_64']
        marker = DEST / ('.' + name + '.headers.json')
        if marker.is_file() and json.loads(marker.read_text())['archive'] == entry['relative_path']:
            print(name + ': headers already installed', flush=True)
            continue
        print(name + ': downloading official public headers and license', flush=True)
        files = []
        with RemoteZip(BASE + entry['relative_path'], open_url) as remote, zipfile.ZipFile(remote) as bundle:
            for member in bundle.infolist():
                parts = PurePosixPath(member.filename).parts[1:]
                if not parts or member.is_dir():
                    continue
                if parts[0] != 'include' and 'LICENSE' not in parts[-1].upper():
                    continue
                if '..' in parts or any(':' in part or '\\' in part for part in parts):
                    raise ValueError('Unexpected archive path')
                target = DEST.joinpath(*parts) if parts[0] == 'include' else DEST / 'licenses' / name / parts[-1]
                target.resolve().relative_to(DEST.resolve())
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, target.open('wb') as stream:
                    shutil.copyfileobj(source, stream)
                files.append(str(target.relative_to(DEST)))
        marker.write_text(json.dumps({'archive': entry['relative_path'], 'validation': 'HTTPS and per-entry ZIP CRC', 'files': files}, indent=2))
        print(f'{name}: {len(files)} headers/license files installed', flush=True)
    print('Project CUDA toolkit: ' + str(DEST), flush=True)


if __name__ == '__main__':
    main()
