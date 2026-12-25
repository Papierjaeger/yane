"""Regression coverage for independent training processes sharing a log root."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from yane.util import logger


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(logger, 'log_root', tmp_path / 'logs')
    monkeypatch.setattr(logger, '_active_run_dir', None)
    monkeypatch.setattr(logger, 'max_log_dirs', 2)
    return logger.log_root


def test_unique_same_second_and_rotation(root):
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with patch.object(logger, 'datetime') as clock:
        clock.now.return_value = timestamp
        paths = [logger.setup_logging('score') for _ in range(5)]
    assert len(set(paths)) == 5
    assert paths[-1].exists()
    assert len(list((root / 'score').iterdir())) == 2


def test_active_process_survives_concurrent_rotation(root, monkeypatch):
    monkeypatch.setattr(logger, 'max_log_dirs', 1)
    ready, release = root.parent / 'ready', root.parent / 'release'
    code = '''import sys,time
from pathlib import Path
from yane.util import logger
logger.log_root=Path(sys.argv[1]);logger.max_log_dirs=1
path=logger.setup_logging('score');ready=Path(sys.argv[2]);tmp=ready.with_suffix('.tmp');tmp.write_text(str(path));tmp.replace(ready)
limit=time.monotonic()+15
while not Path(sys.argv[3]).exists() and time.monotonic()<limit: time.sleep(.02)
assert Path(sys.argv[3]).exists()
(path/'best_genome.pkl').write_bytes(b'test')'''
    env = dict(os.environ)
    parent = str(Path(logger.__file__).resolve().parents[2])
    env['PYTHONPATH'] = parent + os.pathsep + env.get('PYTHONPATH', '')
    child = subprocess.Popen([sys.executable, '-c', code, str(root), str(ready), str(release)], env=env)
    try:
        limit = time.monotonic() + 10
        while time.monotonic() < limit and not ready.exists() and child.poll() is None:
            time.sleep(.02)
        assert ready.exists(), f'child did not start: {child.poll()}'
        first = Path(ready.read_text())
        assert first.is_dir()
        for _ in range(4):
            second = logger.setup_logging('score')
            assert second != first and first.exists()
        release.touch()
        assert child.wait(timeout=10) == 0
        assert (first/'best_genome.pkl').read_bytes() == b'test'
        logger.setup_logging('score')
        assert not first.exists()
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=10)


def test_preserve_unknown_legacy_and_foreign_namespace(root, monkeypatch):
    monkeypatch.setattr(logger, 'max_log_dirs', 1)
    category=root/'score'; category.mkdir(parents=True)
    legacy=category/'2020-01-01_00-00-00'; legacy.mkdir()
    arbitrary=category/'notes'; arbitrary.mkdir()
    foreign=category/'2020-01-01_00-00-00-000000-00000000000000000000000000000000'; foreign.mkdir()
    (foreign/logger._OWNER_FILE).write_text(json.dumps({'namespace':['other',0,None], 'pid':1,'created':1,'closed':False}))
    malformed=category/'2020-01-01_00-00-00-000000-11111111111111111111111111111111'; malformed.mkdir()
    (malformed/logger._OWNER_FILE).write_text('[]')
    current=logger.setup_logging('score')
    assert malformed.exists()
    assert all(x.exists() for x in (legacy,arbitrary,foreign,current))
    (legacy/'summary.json').write_text('{}')
    logger.setup_logging('score')
    assert not legacy.exists()
