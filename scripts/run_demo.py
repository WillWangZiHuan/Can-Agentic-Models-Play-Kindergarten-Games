"""Execute an explicit demonstration script in a fresh native episode.

These are scripted robot controls, not autonomous agent or VLA evaluations.
Each request executes once; a rejected action stops the demonstration.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--script',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(args.script.read_text())
    root=Path(__file__).resolve().parents[1]
    output=args.output.resolve()
    if output.exists():parser.error('Use a new output directory for every demonstration')
    output.parent.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,str(root/'scripts/run_native.py'),'--task',config['task'],
             '--seed',str(config['seed']),'--budget',str(config['budget']),
             '--output',str(output),'--execute','--headless']
    result={'task':config['task'],'scope':'scripted native demonstration; not autonomous policy evaluation','passed':False}
    env=os.environ.copy()
    if config['task']=='curling' and 'curling_stroke_mode' in config:
        env.setdefault('CURLING_STROKE_MODE',config['curling_stroke_mode'])
    with output.with_suffix('.stderr').open('w') as errors,output.with_suffix('.replies.jsonl').open('w') as replies:
        proc=subprocess.Popen(command,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=errors,
                              text=True,start_new_session=True,close_fds=False)
        def receive():
            line=proc.stdout.readline()
            if not line:raise RuntimeError('Native episode ended before a reply')
            replies.write(line);replies.flush()
            return json.loads(line)
        def send(request):
            proc.stdin.write(json.dumps(request)+'\n');proc.stdin.flush()
            return receive()
        try:
            reply=receive()
            if config['task']=='curling':
                result['curling_stroke_mode']=reply['calibration']['task']['curling_stroke_mode']
            for index,request in enumerate(config['requests']):
                if reply['state']['status']!='running':break
                reply=send(request)
                feedback=reply.get('feedback',{})
                # A motion guard can stop after several physics steps. Such a
                # reply has executed=True but the scripted action was cut short.
                if (feedback.get('planning_status') not in (None,'success') or feedback.get('error') or
                        (request['op'] in ('move','gripper','act','start','wait') and not feedback.get('executed'))):
                    result['rejected_action']={'index':index,'request':request,'feedback':feedback}
                    break
            if reply['state']['status']=='running':
                send({'op':'submit','reason':'End of scripted demonstration'})
            proc.stdin.close();proc.stdin=None
            # The terminal reply ends robot control. Native teardown and the
            # full frozen-evidence audit still have to finish; large scenes
            # legitimately need more than three minutes for that audit.
            proc.communicate()
            result['exit_code']=proc.returncode
            if proc.returncode==0:
                score=json.loads((output/'score.json').read_text())
                audit=json.loads((output/'run_audit.json').read_text())
                result['score']=score.get('score');result['unit']=score.get('unit')
                result['task_success']=score.get('success')
                result['passed']=bool(audit['passed'] and 'rejected_action' not in result
                    and score.get('score',0)>=config.get('minimum_score',0)
                    and (not config.get('require_success') or score.get('success')))
        except BaseException as exc:
            result['error']=str(exc)
            raise
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.communicate(timeout=60)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.communicate()
            output.with_suffix('.demo_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
