"""Actual client + HTTP + JSONL subprocess. All model/physics replies are synthetic."""
from copy import deepcopy
from collections import Counter
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from robotower.policy_client import run_client, check_config
from robotower.policy_prompt import SYSTEM, TOOL
from robotower.visual_history import image_nodes

FIXTURE=Path(__file__).parent/'fixtures/offline_robot.py'


class Provider:
    def __init__(self, mode='exhaust', end=100):
        self.mode=mode;self.end=end;self.captures=[];self.peer_ports=[];self.raw_bodies=[]
        self.recalled=set();self.failed=False
        owner=self
        class Handler(BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def log_message(self,*args):pass
            def do_POST(self):
                raw=self.rfile.read(int(self.headers['Content-Length']))
                owner.raw_bodies.append(raw)
                body=json.loads(raw)
                owner.captures.append(body);owner.peer_ports.append(self.client_address[1])
                observations=[]
                for item in body['input']:
                    blocks=item.get('output',item.get('content',[]))
                    if not isinstance(blocks,list):continue
                    for block in blocks:
                        if block.get('type')=='input_text':
                            try:value=json.loads(block['text'])
                            except ValueError:continue
                            if isinstance(value,dict) and 'contract' in value:observations.append(value)
                current=observations[-1];step=current['state']['interactions']
                n=len(owner.captures)
                command={'op':'observe'}
                if step in (20,60) and step not in owner.recalled and owner.mode in ('exhaust','last_submit'):
                    owner.recalled.add(step);command={'op':'observe','history_step':0,'camera':'cam_head'}
                elif owner.mode.startswith('recall') and n==1:
                    command={'op':'observe','history_step':0,'camera':'cam_head'}
                elif owner.mode=='invalid_recall' and n==1:
                    command={'op':'observe','history_step':999,'camera':'../../score.json'}
                elif owner.mode in ('early','last_submit') and step==owner.end-1:
                    command={'op':'submit','reason':'Synthetic fixture completed'}
                elif step==10:command={'op':'depth_points'}
                elif step==30:command={'op':'move','arm':'left_arm','tcp':[0,0,1]}
                elif step%5==1:command={'op':'wait','physics_steps':1}
                elif step%5==2:command={'op':'gripper','arm':'left_arm','opening':1}
                elif step%5==3:command={'op':'act','control':deepcopy(current['control_template']),'physics_steps':1}
                if owner.mode=='invalid_recall' and n==2:command={'op':'submit','reason':'done'}
                call={'type':'function_call','id':f'fc_{n}','call_id':f'call_{n}','name':'robot',
                      'arguments':json.dumps({'request':command})}
                if owner.mode=='duplicate_call' and n==2:call['call_id']='call_1'
                if owner.mode=='malformed' and n==1:call['arguments']='{bad'
                if owner.mode=='nonfinite' and n==1:call['arguments']='{"request":{"op":"gripper","arm":"left_arm","opening":NaN}}'
                if owner.mode in ('malformed','nonfinite') and n==2:call['arguments']='{"request":{"op":"submit","reason":"done"}}'
                output=[{'type':'reasoning','id':f'r_{n}','encrypted_content':f'opaque-{n}','summary':[]},call]
                if owner.mode=='multiple':output.append({**call,'call_id':'another'})
                if owner.mode=='no_tool':output=output[:1]
                status='completed'
                if owner.mode=='recall_incomplete' and n==2:status='incomplete'
                result={'id':f'resp_{n}','status':status,'model':body['model'],'output':output,
                        'usage':{'input_tokens':100,'output_tokens':20,'input_tokens_details':{'cached_tokens':25},
                                 'output_tokens_details':{'reasoning_tokens':5}}}
                if owner.mode=='missing_usage':result.pop('usage')
                if owner.mode=='missing_usage' and n==2:
                    call['arguments']='{"request":{"op":"submit","reason":"done"}}'
                if owner.mode=='delay':time.sleep(.2)
                code=503 if (owner.mode=='http_failure' or (owner.mode=='recall_failure' and n==2)) else 200
                data=json.dumps(result).encode()
                self.send_response(code);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(data)));self.end_headers()
                try:self.wfile.write(data)
                except BrokenPipeError:pass
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.server.daemon_threads=True
    def __enter__(self):
        threading.Thread(target=self.server.serve_forever,daemon=True).start();return self
    def __exit__(self,*args):self.server.shutdown();self.server.server_close()
    @property
    def url(self):return f'http://127.0.0.1:{self.server.server_port}/v1'


def config(root, provider, robot_scenario='normal', model='gpt-6-astra'):
    return {'model':model,'reasoning_effort':'high','max_output_tokens':4096,'base_url':provider.url,
            'robot_command':[sys.executable,str(FIXTURE),'--output',str(root/'sensor'),'--scenario',robot_scenario],
            'image_root':str(root/'sensor'),'robot_timeout_seconds':10,
            'rates_per_million':{'input':1.,'cached_input':.1,'output':2.,'source':'synthetic test rates; not real prices'}}


def exercise(root, mode='exhaust', end=100, robot_scenario='normal', model='gpt-6-astra', cli=False):
    with Provider(mode,end) as provider:
        cfg=config(root,provider,robot_scenario,model)
        if cli:
            path=root/'config.json';path.write_text(json.dumps(cfg))
            env={**os.environ,'ROBOTOWER_API_KEY':'OFFLINE_TEST_TOKEN'}
            process=subprocess.run([sys.executable,'-m','robotower.policy_client','--config',str(path),
                                    '--output',str(root/'policy')],env=env,text=True,capture_output=True,timeout=90)
            result=json.loads((root/'policy/result.json').read_text())
            assert process.returncode==(0 if result['status'] in ('submitted','budget_exhausted') else 1),process.stderr
        else:
            result=run_client(cfg,root/'policy',api_key='OFFLINE_TEST_TOKEN')
    captures=provider.captures
    sent=[json.loads(p.read_text()) for p in (root/'policy/visual/sent').glob('*.request.json')]
    digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
    assert sorted(map(digest,sent))==sorted(map(digest,captures))
    received_hashes=[hashlib.sha256(raw).hexdigest() for raw in provider.raw_bodies]
    sent_hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'policy/visual/sent').glob('*.request.json')]
    assert sorted(received_hashes)==sorted(sent_hashes)
    (root/'http-received-hashes.json').write_text(json.dumps(received_hashes))
    for body in captures:
        assert body['instructions']==SYSTEM and body['tools']==[TOOL]
        assert body['store'] is False and body['parallel_tool_calls'] is False
        wire=json.dumps(body)
        assert 'EVALUATOR_ONLY_9e5a' not in wire and str(root) not in wire
        assert 'OFFLINE_TEST_TOKEN' not in wire
        assert 'previous_response_id' not in body and 'conversation' not in body
        states=[]
        for item in body['input']:
            blocks=item.get('output',item.get('content',[]))
            if not isinstance(blocks,list):continue
            for block in blocks:
                if block.get('type')!='input_text':continue
                try:public=json.loads(block['text'])
                except ValueError:continue
                if isinstance(public,dict) and 'contract' in public:states.append(public['state']['interactions'])
        latest=max(states)
        receipt=json.loads((root/f'policy/visual/receipts/{latest:03d}.json').read_text())
        expected=['data:image/png;base64,'+b['data'] for b in receipt['content'] if b['type']=='image']
        images=[n['image_url'] for n in image_nodes(body)]
        if len(images)==4:
            initial=json.loads((root/'policy/visual/receipts/000.json').read_text())
            expected.append('data:image/png;base64,'+initial['content'][2]['data'])
        assert Counter(images)==Counter(expected)  # actual transmitted bytes, not just image count
    return result,captures,cfg,provider.peer_ports


@pytest.mark.parametrize('mode,expected',[('exhaust','budget_exhausted'),('last_submit','submitted')])
def test_full_100_interactions_actual_http_and_jsonl(tmp_path,mode,expected):
    result,captures,cfg,ports=exercise(tmp_path,mode)
    assert result['status']==expected and result['robot_interactions']==100
    assert result['robot_requests_sent']==100 and result['model_requests']==102
    assert result['history_recalls']==result['successful_recalls']==2
    assert result['pending_action'] is None and result['pending_model'] is None
    assert result['usage']['input_tokens']==10200 and result['usage']['output_tokens']==2040
    assert result['usage']['estimated_usd']==pytest.approx(102*.0001175)
    assert len(set(ports))==1  # upstream connection reused
    counts=[len(list(image_nodes(body))) for body in captures]
    assert counts.count(4)==2 and set(counts)=={3,4}
    assert len((tmp_path/'sensor/requests.jsonl').read_text().splitlines())==100
    assert len(list((tmp_path/'policy/visual/receipts').glob('*.json')))==101
    # The full original reasoning sequence survives every subsequent request.
    assert [x['encrypted_content'] for x in captures[-1]['input'] if x.get('type')=='reasoning']==[f'opaque-{n}' for n in range(1,102)]
    for body in captures:
        for item in body['input']:
            for block in item.get('output',item.get('content',[])) if isinstance(item.get('output',item.get('content',[])),list) else []:
                if block.get('type')=='input_text' and '"contract"' in block.get('text',''):
                    assert json.loads(block['text'])['state']['status']=='running'
    # Reusing the episode directory fails before creating another robot or model request.
    with pytest.raises(FileExistsError):run_client(cfg,tmp_path/'policy',api_key='OFFLINE_TEST_TOKEN')


@pytest.mark.parametrize('model',['gpt-6-astra','gpt-6.1-sol','gpt-6.1-terra'])
def test_three_models_same_prompt_tools_and_early_submit(tmp_path,model):
    result,captures,_,_=exercise(tmp_path,'early',end=2,model=model)
    assert result['status']=='submitted' and result['robot_interactions']==2 and len(captures)==2


@pytest.mark.parametrize('mode', ['http_failure','no_tool','multiple','duplicate_call','recall_failure','recall_incomplete'])
def test_model_failure_does_not_retry_or_replay(tmp_path,mode):
    result,captures,_,_=exercise(tmp_path,mode)
    assert result['status']=='interrupted'
    expected=1 if mode=='duplicate_call' else 0
    assert result['robot_requests_sent']==expected
    assert len(captures)==(2 if mode in ('duplicate_call','recall_failure','recall_incomplete') else 1)
    if mode.startswith('recall'):
        pending=json.loads((tmp_path/'policy/visual/archive/pending.json').read_text())
        assert len(pending['pending'])==1


@pytest.mark.parametrize('scenario',['lost_reply','hidden_reply','bad_counter','recovered_reply'])
def test_unconfirmed_robot_action_is_retained_not_replayed(tmp_path,scenario):
    result,captures,_,_=exercise(tmp_path,robot_scenario=scenario)
    assert result['status']=='interrupted' and result['pending_action']=='call_1'
    assert len(captures)==1 and result['robot_requests_sent']==1
    assert len((tmp_path/'sensor/requests.jsonl').read_text().splitlines())==1
    assert (tmp_path/'policy/actions/0001.intent.json').exists()
    assert not (tmp_path/'policy/actions/0001.delivery.json').exists()


@pytest.mark.parametrize('mode,steps',[('invalid_recall',1),('malformed',2),('nonfinite',2),('missing_usage',2)])
def test_invalid_lookup_malformed_action_and_unknown_usage(tmp_path,mode,steps):
    result,captures,_,_=exercise(tmp_path,mode)
    assert result['status']=='submitted' and result['robot_interactions']==steps
    if mode=='invalid_recall':assert result['history_recalls']==1 and result['successful_recalls']==0
    if mode in ('malformed','nonfinite'):assert (tmp_path/'sensor/requests.jsonl').read_text().splitlines()[0]=='null'
    if mode=='missing_usage':assert all(v is None for v in result['usage'].values())
