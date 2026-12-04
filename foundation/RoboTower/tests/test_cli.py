import json
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
from robotower import cli, gpu_binding


def test_help_does_not_import_native_runtime(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(['--help'])
    assert exc.value.code == 0
    assert 'doctor' in capsys.readouterr().out
    assert 'isaacsim' not in sys.modules


def test_missing_runtime_fails_before_launch(tmp_path, capsys):
    assert cli.main(['doctor', '--robodojo-root', str(tmp_path / 'missing')]) == 2
    report = json.loads(capsys.readouterr().out)
    assert not report['passed'] and not report['gpu_simulation_started']
    assert not next(c for c in report['checks'] if c['check'] == 'robodojo_revision')['passed']


def test_invalid_budget_rejected_without_runtime(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(['run', '--robodojo-root', str(tmp_path), '--output', str(tmp_path / 'run'), '--budget', '0'])
    assert exc.value.code == 2
    assert not (tmp_path / 'run').exists()


def test_existing_episode_never_overwritten(tmp_path, monkeypatch):
    output = tmp_path / 'run'; output.mkdir(); marker = output / 'original'; marker.write_text('retain')
    monkeypatch.setattr(cli, 'inspect_runtime', lambda root: {'passed': True})
    with pytest.raises(ValueError, match='never overwritten'):
        cli.run(SimpleNamespace(robodojo_root=tmp_path, output=output))
    assert marker.read_text() == 'retain'


def test_renderer_matches_uuid_not_gpu_ordinal(monkeypatch):
    identity = '00112233445566778899aabbccddeeff'
    cuda = SimpleNamespace(device_count=lambda: 1,
        get_device_properties=lambda _: SimpleNamespace(uuid=identity))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda))
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    monkeypatch.delenv('SLURM_STEP_GPUS', raising=False)
    monkeypatch.setattr(gpu_binding.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=
        'GPU0:\n deviceUUID = ffffffffffffffffffffffffffffffff\nGPU2:\n deviceUUID = '+identity+'\n'))
    result = gpu_binding.allocated_renderer()
    assert result['vulkan_renderer_ordinal'] == 2
    assert result['slurm_physical_gpu'] is None
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    with pytest.raises(RuntimeError, match='Slurm step'):
        gpu_binding.allocated_renderer()
    monkeypatch.setenv('SLURM_STEP_GPUS', '5')
    assert gpu_binding.allocated_renderer()['slurm_physical_gpu'] == 5


def test_runtime_preflight_rejects_untracked_importable_source(tmp_path):
    import subprocess
    def git(*args):
        subprocess.run(['git','-C',str(tmp_path),*args],check=True,capture_output=True)
    git('init','-q')
    (tmp_path/'env').mkdir()
    (tmp_path/'env'/'baseline.py').write_text('value = 1\n')
    git('add','env/baseline.py')
    git('-c','user.name=Local acceptance','-c','user.email=local@example.invalid','commit','-qm','fixture')
    def check():
        return next(c['passed'] for c in cli.inspect_runtime(tmp_path)['checks']
                    if c['check']=='native_source_unmodified')
    assert check()
    (tmp_path/'env'/'injected.py').write_text('value = 2\n')
    assert not check()


def test_source_package_preflight_rejects_wrong_import_origin(tmp_path, monkeypatch):
    entry = cli.runtime_lock()['native_source_packages']['isaaclab']
    folder = tmp_path / entry['path']
    (folder/'config').mkdir(parents=True)
    (folder/'config/extension.toml').write_text('[package]\nversion = "'+entry['version']+'"\n')
    origin = folder/'isaaclab/__init__.py'
    monkeypatch.setattr(cli.importlib.util, 'find_spec',
                        lambda name: SimpleNamespace(origin=str(origin)) if name == 'isaaclab' else None)
    def check():
        return next(c['passed'] for c in cli.inspect_runtime(tmp_path)['checks']
                    if c['check'] == 'isaaclab_source')
    assert check()
    origin = tmp_path/'unrelated/isaaclab/__init__.py'
    assert not check()
