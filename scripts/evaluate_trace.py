"""Offline only. Reads evaluator-side poses, never returns them to a live policy."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'foundation/RoboTower/src')]
from agentbenchmark.export import read_scene
from agentbenchmark.evaluation import load_trace,evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True)
    p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--contacts',type=Path,help='Contact record; native captures default to contacts.jsonl.gz beside the trace')
    a=p.parse_args();scene=read_scene(a.scene);trace=load_trace(a.trace);contacts=None
    from agentbenchmark.household_scenes import NAMES as HOUSEHOLD_NAMES
    from agentbenchmark.challenge_scenes import NAMES as CHALLENGES
    from agentbenchmark.contacts import replay_contacts
    contact_path=a.contacts
    if contact_path is None and trace.source=='native_capture':
        contact_path=a.trace.with_name('contacts.jsonl.gz')
        if not contact_path.is_file():
            p.error('Native scores require --contacts or contacts.jsonl.gz beside the trace')
    if contact_path is not None:
        contacts=replay_contacts(scene,trace,contact_path,contact_path.with_name('apparatus_clock.json'))
    elif scene.task in CHALLENGES or scene.task in HOUSEHOLD_NAMES:
        p.error('Contact-based tasks require --contacts contacts.jsonl.gz')
    result=evaluate(scene,trace,contacts)
    if contacts is not None:
        result['contact_audit']=contacts
    with a.output.open('x') as out:out.write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'task':result['task'],'score':result['score'],'native_task_accepted':False}))


if __name__=='__main__':main()
