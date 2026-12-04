"""Audit recorded policy egress against this attempt's immutable public RGB archive."""
import argparse,base64,hashlib,json,sys
from collections import Counter
from pathlib import Path
from importlib import import_module
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--policy',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=a.policy.resolve()
sys.path[:0]=[str(root/'client_source')]
capture=root/'client_source'
package = 'agentbenchmark'
if not (capture/package/'__init__.py').is_file():
    raise FileNotFoundError(f'Missing captured policy source in {capture}')
validate_content = import_module(f'{package}.policy_visual').validate_content
audit_surface = import_module(f'{package}.native_policy').audit_surface
prompt = import_module(f'{package}.policy_prompt')
SYSTEM, INSTRUCTION = prompt.SYSTEM, prompt.INSTRUCTION
from robotower.visual_history import image_nodes
condition=json.loads((root/'condition.json').read_text());task=condition['task']
mode_arg=({'curling_mode':condition['curling_stroke_mode']} if 'curling_stroke_mode' in condition else {})
experience=condition.get('experience')
instruction=INSTRUCTION
review_images=[]
if experience is not None:
 packet = import_module(f'{package}.experience_protocol').packet
 instruction,review_images=packet(experience)
 assert task=='curling' and condition['instruction']==instruction
archive={};receipts=[]
for path in sorted((root/'visual/receipts').glob('*.json')):
 raw=json.loads(path.read_text());validate_content(raw,task,**mode_arg)
 public=json.loads(raw['content'][0]['text']);step=public['state']['interactions']
 receipts.append(step)
 archive[step]=Counter(hashlib.sha256(base64.b64decode(b['data'],validate=True)).hexdigest() for b in raw['content'] if b['type']=='image')
all_hashes=set().union(*(set(x) for x in archive.values()))
recall_path=root/'visual/archive/recalls.jsonl'
recalls={row['recall_id']:row for row in
         [json.loads(line) for line in recall_path.read_text().splitlines()]} if recall_path.exists() else {}
recall_uses=Counter();exact_images=True
rows=[]
def start_time(path):
 return json.loads(path.with_name(path.name.replace('.request.json','.audit.json')).read_text())['started_unix']
request_paths=sorted((root/'visual/sent').glob('*.request.json'),key=start_time)
for request_number,path in enumerate(request_paths):
 request=json.loads(path.read_text());audit_surface(request,task)
 report=json.loads(path.with_name(path.name.replace('.request.json','.audit.json')).read_text())
 latest=report['latest_step']
 recall_ids=report.get('recall_ids',[])
 assert len(set(recall_ids))==len(recall_ids) and set(recall_ids)<=set(recalls)
 recall_uses.update(recall_ids)
 expected=archive[latest].copy()
 for identifier in recall_ids:
  recalled=recalls[identifier]
  assert recalled['history_step']<=latest and recalled['sha256'] in archive[recalled['history_step']]
  expected[recalled['sha256']]=max(expected[recalled['sha256']],1)
 practice=report.get('practice_images_sha256',[])
 if experience is not None:
  expected_review=[img['sha256'] for img in review_images] if request_number==0 else []
  assert practice==expected_review
  expected.update(practice)
 hashes=Counter(hashlib.sha256(base64.b64decode(n['image_url'].split(',',1)[1],validate=True)).hexdigest() for n in image_nodes(request['input']))
 exact_images &= hashes==expected
 assert not (set(hashes)-all_hashes-set(practice))
 assert all(hashes[h]>=count for h,count in archive[latest].items())
 assert set(hashes)-set(practice)<=set().union(*(set(v) for k,v in archive.items() if k<=latest))
 for item in request['input']:
  if item.get('type')=='message' and item.get('role') in ('developer','user'):
   texts=[b.get('text','') for b in item.get('content',[]) if b.get('type')=='input_text']
   assert texts==[SYSTEM] if item['role']=='developer' else texts and texts[0]==instruction
 rows.append({'request':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'latest_step':latest,'images':sum(hashes.values()),'http_status':report.get('http_status'),
              'inference_completed':report.get('inference_completed')})
result=json.loads((root/'result.json').read_text())
checks={'only_public_observation_receipts':bool(receipts),
        'sequential_receipts':receipts==list(range(result['robot_interactions']+1)),
        'all_images_from_same_episode':not bool(review_images),
        'only_current_and_explicit_recall_images':exact_images,
        'each_recall_used_for_one_inference':all(count==1 for count in recall_uses.values()),'all_current_three_views_present':True,
        'only_robot_tool_capability':True,'only_frozen_user_and_system_instructions':True,
        'no_inference_after_terminal':all(x['latest_step']<result['robot_interactions'] for x in rows) if result['status'] in ('submitted','budget_exhausted') else True}
if experience is not None:
 checks.pop('all_images_from_same_episode')
 checks['only_declared_practice_and_current_images']=exact_images
 checks['allowed_same_round_lookups']=len(recalls)<=6
report={'passed':bool(rows) and all(checks.values()),'task':task,'checks':checks,'requests':rows,
        'public_receipts':len(receipts),'recall_request_use_counts':dict(recall_uses),'model_status':result['status'],
        'scope':'Recorded model egress and public RGB archive; native planner/contact audits are separate',
        'same_allowed_modalities_as_robotower':True,'task_body_and_native_wrapper_differ':True}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'passed':report['passed'],'task':task,'requests':len(rows),'receipts':len(receipts)}))
assert report['passed']
