"""Synthetic JSONL fixture: real protocol/budget handler, no robot dynamics."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from robotower.observation import packet, ARMS, CAMERAS
from robotower.observation_base import CONTROLS
from robotower.protocol import Episode, process_request


def public(root, episode, feedback=None):
    step=episode.used
    state={'robot_joints':{},'robot_grippers':{},'robot_tcp':{},'status':episode.status,
           'interactions':step,'remaining_budget':100-step,'physics_steps':episode.physics_steps}
    for arm,x in zip(ARMS,(-.3,.3)):
        state['robot_joints'][arm]=[0.]*6;state['robot_grippers'][arm]=[.02,.02]
        state['robot_tcp'][arm]={'position':[x,-.2,1.],'orientation_wxyz':[1.,0.,0.,0.],
                              'base_position':[x,-.45,.765],'gripper_joints':[.02,.02]}
    controls={key:{'position':[0.]*(6 if 'arm' in key else 2),'velocity':[0.]*(6 if 'arm' in key else 2)} for key in CONTROLS}
    sensors={camera:{'intrinsic_matrix':[[400.,0.,320.],[0.,400.,240.],[0.,0.,1.]],
                     'world_from_optical':np.eye(4).tolist()} for camera in CAMERAS}
    images={}
    for i,camera in enumerate(CAMERAS):
        path=root/f'{step:03d}_{camera}.png';Image.new('RGB',(640,480),(step,i,71)).save(path)
        images[camera]=str(path)
    model={arm:{'urdf_sha256':'b'*64,'base_pose':[0,0,0,1,0,0,0],'tcp_bias_m':.145,
                'ee_link':'tip','root_link':'base','arm_joint_names':[f'j{i}' for i in range(6)],
                'gripper_joint_names':['g0','g1'],
                'joints':[{'name':'j0','type':'revolute','parent':'base','child':'tip',
                           'parent_from_joint':np.eye(4).tolist(),'axis':[0,0,1]}]} for arm in ARMS}
    return packet('ready' if step==0 else 'result',state,controls,images,sensors,feedback,
                  robot_model=model if step==0 else None)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scenario',default='normal');args=p.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False)
    # A hidden evaluator sentinel must never enter the policy, even after submit.
    (root/'score.json').write_text('{"private_sentinel":"EVALUATOR_ONLY_9e5a","submission_height_m":99.99}')
    assert "ROBOTOWER_API_KEY" not in os.environ
    episode=Episode()
    print(json.dumps(public(root,episode)),flush=True)
    with (root/'requests.jsonl').open('w') as log:
        for line in sys.stdin:
            log.write(line);log.flush()
            def execute(request):
                episode.physics_steps+=1
                if request['op']=='move':return {'executed':False,'planning_status':'failed'}
                return {'executed':True}
            feedback=process_request(line,episode,execute)
            if args.scenario=='slow_reply':time.sleep(.2);break
            if args.scenario=='lost_reply':break  # command accepted, no reply; never replay
            value=public(root,episode,feedback)
            if args.scenario=='hidden_reply':value['state']['objects']={'secret':'EVALUATOR_ONLY_9e5a'}
            if args.scenario=='bad_counter':value['state']['interactions']+=1
            if args.scenario=='recovered_reply':value['request_delivery']='previous_response_recovered_current_not_sent'
            print(json.dumps(value),flush=True)
            if episode.status!='running':break
    (root/'fixture_result.json').write_text(json.dumps({'interactions':episode.used,'status':episode.status,
                                                     'synthetic':True,'physics_started':False}))

if __name__=='__main__':main()
