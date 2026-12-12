import hashlib
import io
import json
import os
from pathlib import Path
import signal
import shutil
import tarfile
import tempfile

def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

def verify_archive(path):
    with tarfile.open(path, 'r:gz') as archive:
        manifest = json.load(archive.extractfile('ARCHIVE_MANIFEST.json'))
        actual = {m.name for m in archive.getmembers() if m.isfile()}
        assert actual == set(manifest['files']) | {'ARCHIVE_MANIFEST.json'}
        for name, entry in manifest['files'].items():
            value = hashlib.sha256()
            size = 0
            with archive.extractfile(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    size += len(block)
                    value.update(block)
            assert size == entry['bytes'] and value.hexdigest() == entry['sha256'], name
    return manifest

def archive_directory(source, target):

    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in source.rglob('*') if p.is_file())
    assert files and all(not p.is_symlink() for p in files)
    manifest = {'version': 1, 'files': {
        p.relative_to(source).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)}
        for p in files}}
    if target.exists():
        assert verify_archive(target) == manifest
        return target
    fd, temporary = tempfile.mkstemp(prefix='.' + target.name, dir=target.parent)
    os.close(fd)
    temporary = Path(temporary)
    try:
        with tarfile.open(temporary, 'w:gz', compresslevel=1) as archive:
            for file in files:
                archive.add(file, arcname=file.relative_to(source).as_posix(), recursive=False)
            data = json.dumps(manifest, sort_keys=True).encode()
            entry = tarfile.TarInfo('ARCHIVE_MANIFEST.json')
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
        assert verify_archive(temporary) == manifest
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target

def archive_closed_world(instance):
    destination = os.environ.get('ANYTOOL_WORLD_ARCHIVES')
    if not destination:
        return
    assert instance and '/' not in instance and instance not in {'.', '..'}
    source = Path(os.environ['APPWORLD_ROOT']) / 'experiments/outputs' / instance
    try:
        target = Path(destination) / (instance + '.tar.gz')
        if not source.exists() and target.exists():
            verify_archive(target)
            return
        archive_directory(source, target)
        local_root = Path(os.environ['APPWORLD_ROOT']).resolve()
        assert source.resolve().is_relative_to(local_root)
        assert str(local_root).startswith('/tmp/anytool-appworld/')

        shutil.rmtree(source)
    except BaseException:

        marker = Path(os.environ['APPWORLD_ROOT']) / 'STORAGE_ERROR'
        marker.write_text('Closed sandbox archival failed: ' + instance + '\n')
        launcher = os.environ.get('ANYTOOL_TASK_LAUNCHER_PID')
        if launcher:
            os.kill(int(launcher), signal.SIGTERM)
        raise

def read_archive_member(archive_path, name):
    with tarfile.open(archive_path, 'r:gz') as archive:
        manifest = json.load(archive.extractfile('ARCHIVE_MANIFEST.json'))
        record = manifest['files'].get(name)
        if record is None:
            return None
        data = archive.extractfile(name).read()
        assert len(data) == record['bytes']
        assert hashlib.sha256(data).hexdigest() == record['sha256']
        return data
