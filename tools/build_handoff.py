"""Build a source-only handoff with a closed file selection and SHA256 manifest.

Standard library only. Never connects to a device, downloads, deletes a prior
release or bundles virtual environments, credentials, weights or experiment data.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = ('README.md', 'LICENSE', 'NOTICE.md', 'SR300_step_target_M4.stl',
              'run_gen3.ps1', 'run_windows.ps1', 'setup_windows.ps1')
DOC_FILES = ('RUNBOOK.md', 'NETWORK.md', 'ARCHITECTURE.md', 'EXPERIMENT.md',
             'DELIVERY.md', 'DGX_SPARK.md', 'run_summary.json', 'VALIDATION.json')
TEXT_SUFFIXES = {'.py', '.ps1', '.sh', '.json', '.txt', '.yaml', '.yml',
                 '.c', '.cpp', '.cu', '.h', '.hpp', '.metal', '.toml'}
SKIP_DIRS = {'.venv', '.venv-windows', '.venv-camera', '.runtime-windows',
             '__pycache__', 'build', '.git', 'debug', 'weights', 'downloads',
             'demo_data', 'archive', 'dist'}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_files():
    chosen = {ROOT/name for name in ROOT_FILES}
    chosen.update(ROOT/'docs/handoff'/name for name in DOC_FILES)
    chosen.add(ROOT/'tools/build_handoff.py')
    for folder in ('gen3', 'upstream/learning', 'upstream/mycpp',
                   'upstream/bundlesdf/mycuda', 'upstream/tests'):
        for path in (ROOT/folder).rglob('*'):
            relative = path.relative_to(ROOT)
            if any(part in SKIP_DIRS for part in relative.parts):
                continue
            if path.is_file() and (path.suffix in TEXT_SUFFIXES or 'LICENSE' in path.name
                                  or path.name in ('README.md', 'IMPLEMENTATION_STATUS.md')):
                chosen.add(path)
    # Keep the upstream Python modules used by the various inference backends;
    # omit its unrelated assets, datasets, training outputs and old walkthroughs.
    for path in (ROOT/'upstream').iterdir():
        if path.is_file() and (path.suffix in TEXT_SUFFIXES or path.name == 'LICENSE'):
            chosen.add(path)
    for path in sorted(chosen):
        if not path.is_file():
            raise FileNotFoundError(f'Required delivery file missing: {path.relative_to(ROOT)}')
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f'Linked/outside source rejected: {path}')
        if path.stat().st_size > 5*1024*1024:
            raise ValueError(f'Unexpected large source file: {path}')
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        yield path


def build(name):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in name):
        raise ValueError('Use a simple ASCII release name')
    destination = ROOT/'dist'
    destination.mkdir(exist_ok=True)
    stage, archive = destination/name, destination/(name+'.zip')
    if stage.exists() or archive.exists():
        raise FileExistsError('Release already exists; choose another --name, never overwrite a verified package')
    files = list(source_files())
    stage.mkdir()
    manifest = dict(name=name, created_utc=datetime.now(timezone.utc).isoformat(),
                    distribution='source only; environment and weights required separately', files=[])
    for path in files:
        relative = path.relative_to(ROOT)
        target = stage/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest['files'].append(dict(path=relative.as_posix(), bytes=target.stat().st_size,
                                      sha256=sha256(target)))
    (stage/'MANIFEST.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as output:
        for path in sorted(stage.rglob('*')):
            if path.is_file():
                output.write(path, (Path(name)/path.relative_to(stage)).as_posix())
    with zipfile.ZipFile(archive) as output:
        if output.testzip() is not None:
            raise ValueError('Archive CRC failed')
        for entry in manifest['files']:
            data = output.read(name+'/'+entry['path'])
            if hashlib.sha256(data).hexdigest() != entry['sha256']:
                raise ValueError('Archived file differs from manifest: '+entry['path'])
    digest = sha256(archive)
    archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n', encoding='ascii')
    print(json.dumps(dict(archive=str(archive), stage=str(stage), files=len(files),
                         bytes=archive.stat().st_size, sha256=digest), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='Gen3-FoundationPose-demo-source-20261116')
    build(parser.parse_args().name)
