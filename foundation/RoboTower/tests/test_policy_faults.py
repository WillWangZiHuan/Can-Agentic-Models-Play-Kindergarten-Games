"""Failures before/after delivery remain explicit and cannot restart a physical run."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from robotower.policy_client import check_config, run_client
from test_policy_client import Provider, config, exercise


def test_failed_robot_launch_retains_interrupted_result(tmp_path):
    with Provider() as provider:
        cfg=config(tmp_path,provider);cfg['robot_command']=['/does/not/exist/robot']
        result=run_client(cfg,tmp_path/'policy',api_key='OFFLINE_TEST_TOKEN')
        assert not provider.captures
    assert result['status']=='interrupted' and result['model_requests']==0
    assert (tmp_path/'policy/error.json').exists()
    assert result['usage']['estimated_usd'] is None


def test_existing_output_cannot_launch_and_missing_key_cannot_create(tmp_path):
    with Provider() as provider:
        cfg=config(tmp_path,provider)
        def forbidden(*args,**kwargs):raise AssertionError('Robot was launched')
        with pytest.raises(ValueError):run_client(cfg,tmp_path/'unused',api_key=None,robot_factory=forbidden)
        assert not (tmp_path/'unused').exists()
        (tmp_path/'old').mkdir()
        with pytest.raises(FileExistsError):run_client(cfg,tmp_path/'old',api_key='OFFLINE_TEST_TOKEN',robot_factory=forbidden)
        assert not provider.captures


@pytest.mark.parametrize('field,value', [('base_url','http://example.org/v1'),('base_url','https://key:secret@example.org'),
    ('robot_command','robotower run'),('reasoning_effort','unknown'),('max_output_tokens',True),
    ('model_timeout_seconds',float('nan')),('model_timeout_seconds',0),('model','unexpected')])
def test_invalid_config_fails_before_model_or_robot(tmp_path,field,value):
    with Provider() as provider:
        cfg=config(tmp_path,provider);cfg[field]=value
        with pytest.raises(ValueError):check_config(cfg)


def test_cli_strips_key_from_robot_and_keeps_source_and_timing_evidence(tmp_path):
    result,captures,_,_=exercise(tmp_path,'early',end=2,cli=True)
    assert result['status']=='submitted'
    assert all(v>=0 for v in result['timings'].values())
    assert result['wall_seconds']>=sum(result['timings'].values())
    condition=json.loads((tmp_path/'policy/condition.json').read_text())
    import hashlib
    for name,digest in condition['source_sha256'].items():
        assert hashlib.sha256((tmp_path/'policy/client_source'/name).read_bytes()).hexdigest()==digest
    for path in (tmp_path/'policy').rglob('*'):
        if path.is_file():assert b'OFFLINE_TEST_TOKEN' not in path.read_bytes()


@pytest.mark.parametrize('side',['model','robot'])
def test_actual_timeout_keeps_pending_and_never_retries(tmp_path,side):
    with Provider('delay' if side=='model' else 'exhaust') as provider:
        cfg=config(tmp_path,provider,'slow_reply' if side=='robot' else 'normal')
        cfg[side+'_timeout_seconds']=.05 if side=='model' else .1
        if side=='robot':
            # Give initialization time to emit its initial three PNGs; shorten only action receive.
            from robotower.policy_io import RobotProcess
            class SlowRobot(RobotProcess):
                def receive(self):
                    return super().receive()
                def send(self,command):
                    self.timeout=.05
                    return super().send(command)
            cfg['robot_timeout_seconds']=10
            factory=SlowRobot
        else:factory=None
        result=run_client(cfg,tmp_path/'policy',api_key='OFFLINE_TEST_TOKEN',robot_factory=factory)
    assert result['status']=='interrupted' and len(provider.captures)==1
    assert result['pending_action']==('call_1' if side=='robot' else None)
    assert result['pending_model']==(1 if side=='model' else None)
    assert result['robot_requests_sent']==(1 if side=='robot' else 0)
