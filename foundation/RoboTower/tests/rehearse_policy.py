"""Durable localhost acceptance using the installed client CLI; no paid API/GPU."""
import argparse
import hashlib
import json
from pathlib import Path
from test_policy_client import exercise
from robotower.visual_history import image_nodes


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False)
    cases=[('exhaust','normal'),('last_submit','normal'),('early','normal'),
           ('recall_failure','normal'),('recall_incomplete','normal'),('exhaust','lost_reply')]
    report={'synthetic_only':True,'real_model_calls':0,'gpu_started':False,'cases':[]}
    for mode,robot in cases:
        directory=root/(mode+'_'+robot);directory.mkdir()
        result,captures,cfg,ports=exercise(directory,mode,end=2 if mode=='early' else 100,robot_scenario=robot,cli=True)
        counts=[len(list(image_nodes(body))) for body in captures]
        if mode in ('exhaust','last_submit') and robot=='normal':
            assert result['robot_interactions']==100 and result['robot_requests_sent']==100
            assert result['status']==('submitted' if mode=='last_submit' else 'budget_exhausted')
            assert result['model_requests']==102 and result['history_recalls']==2 and counts.count(4)==2
            assert all(n in (3,4) for n in counts)
        elif mode=='early':assert result['status']=='submitted' and result['robot_interactions']==2
        else:
            assert result['status']=='interrupted'
            if robot=='lost_reply':assert result['pending_action']=='call_1' and result['robot_requests_sent']==1
            else:
                assert result['robot_requests_sent']==0
                pending=json.loads((directory/'policy/visual/archive/pending.json').read_text())
                assert len(pending['pending'])==1
        report['cases'].append({'case':directory.name,'result':result,'actual_http_requests':len(captures),
            'image_counts':counts,'exact_http_body_matches_saved_requests':True,
            'upstream_tcp_connections':len(set(ports)),
            'received_body_sha256':json.loads((directory/'http-received-hashes.json').read_text())})
        print(directory.name, result['status'],result['robot_interactions'],flush=True)
    report['passed']=True
    (root/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
