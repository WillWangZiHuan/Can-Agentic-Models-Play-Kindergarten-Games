"""Native preview or bounded JSONL policy interface."""
import argparse
import json
import os
from pathlib import Path
import sys
import signal
import time
import traceback


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=('preview','stdio'),default='stdio')
    p.add_argument('--budget',type=int,default=100,choices=range(1,101))
    p.add_argument('--layout',type=int,choices=(0,1,2),default=0)
    p.add_argument('--audit-observation-boundary',action='store_true')
    p.add_argument('--acceptance-tail',action='store_true',help='Research-only 10 s trace; official score still uses 3 s')
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    if args.acceptance_tail and (not args.audit_observation_boundary or args.mode != 'stdio'):
        p.error('--acceptance-tail requires stdio and --audit-observation-boundary')
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    args.enable_cameras=True
    args.output.mkdir(parents=True,exist_ok=False)
    replies=os.fdopen(os.dup(sys.stdout.fileno()),'w',buffering=1)
    sys.stdout.flush();os.dup2(sys.stderr.fileno(),sys.stdout.fileno());sys.stdout=sys.stderr
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args,wait_for_latest_cameras
    add_zero_delay_kit_args(args)
    app=AppLauncher(args).app
    # Kit installs its own signal handlers; restore orderly evidence finalization.
    signal.signal(signal.SIGTERM, interrupted)
    from robotower.environment import RoboTowerEnv,build_config
    from robotower.control import SpatialControl
    from robotower.observation import packet, save_manifest
    from robotower.rgb import RGBCapture
    from robotower.protocol import INSTRUCTION, VERSION, process_request
    from robotower.recording import VideoRecorder
    import numpy as np
    from PIL import Image
    from dataclasses import asdict
    journal=(args.output/'events.jsonl').open('w')
    def record(d):
        journal.write(json.dumps({'wall_time':time.time(),**d})+'\n');journal.flush()
    env=None;video=None;motion_trace=None;acceptance_trace=None;evaluation_trace=None
    try:
        env=RoboTowerEnv(build_config(0),app,args.budget,layout_id=args.layout)
        env.reset(seed=[0])
        initial=env.snapshot()
        surface_checks={name: obj['world_bounds'][0][2] >= env.tabletop_z-.003
                        for name,obj in initial['objects'].items()}
        material_checks={}
        for name,obj in env.objects.items():
            com,_=obj.get_com()
            # Isaac 5.1's SingleRigidPrim exposes inertia through its owned view.
            # Physics tensors return column-major inertia about COM in prim axes.
            live={'mass_kg':float(obj.get_mass()),
                  'center_of_mass_local':np.asarray(com.tolist()).reshape(3).tolist(),
                  'inertia_local_kg_m2':np.asarray(obj._rigid_prim_view.get_inertias()[0].tolist()).reshape(3,3,order='F').tolist()}
            expected=initial['objects'][name]
            checks={key:bool(np.allclose(value,expected[key],rtol=1e-5,
                                         atol=1e-10 if key=='inertia_local_kg_m2' else 1e-7))
                    for key,value in live.items()}
            material_checks[name]={'physics_engine':live,'matches_observation':checks,
                                   'passed':all(checks.values())}
        initialization={'objects_above_table':surface_checks,'state':initial,
                        'table_asset':env.layout['Table'],'dt_seconds':env.dt,
                        'physics_material_checks':material_checks,
                        'robot_joint_limits':[
                            {'joint_names':key.joint_names,
                             'position_limits_rad':key.data.joint_pos_limits[0].detach().cpu().tolist()}
                            for key in env.robot_manager.robot_key],
                        'passed':all(surface_checks.values()) and all(c['passed'] for c in material_checks.values())}
        (args.output/'initialization.json').write_text(json.dumps(initialization,indent=2)+'\n')
        if not initialization['passed']:
            raise RuntimeError('Native initialization failed surface or physical material checks')
        spatial=SpatialControl(env,record)
        rgb=RGBCapture(env.camera_manager, spatial.feedback, args.output)
        planner_inputs={}
        import hashlib
        for name,robot in spatial.robots.items():
            planner=spatial.manager.planner[robot.robot_name]
            # The planner works in robot-local coordinates. Check its actual
            # collision slab, not only the public calibration declaration.
            table=planner.scene_model['cuboid']['table']
            planner_top=table['pose'][2]+table['dims'][2]/2+robot.entity_origin_pose[2]
            if not np.isclose(planner_top,env.tabletop_z,atol=1e-9,rtol=0):
                raise RuntimeError('Planner and physical tabletop calibration disagree')
            model=Path(planner.robot_cfg['robot_cfg']['kinematics']['urdf_path']).read_bytes()
            (args.output/f'planner_{name}.urdf').write_bytes(model)
            planner_inputs[name]={'operating_limits':planner.operating_limits,
                'urdf_sha256':hashlib.sha256(model).hexdigest(),
                'joint_names':planner.cspace_joint_names,'fixed_scene':planner.scene_model,
                'tabletop_world_z_m':float(planner_top),'tabletop_matches_physics':True}
        (args.output/'planner_input_audit.json').write_text(json.dumps(planner_inputs,indent=2)+'\n')
        (args.output/'robot_calibration.json').write_text(json.dumps(spatial.feedback.provenance,indent=2)+'\n')
        if args.mode=='stdio':save_manifest(args.output,spatial.feedback.provenance)
        video=VideoRecorder(env,args.output/'videos')
        motion_trace=(args.output/'motion_trace.jsonl').open('w')
        video.phase='interaction'
        if args.audit_observation_boundary:
            acceptance_trace=(args.output/'physics_trace.jsonl').open('w')
            evaluation_trace=(args.output/'evaluation_trace.jsonl').open('w')
            def evaluation_observer(state,bounds):
                evaluation_trace.write(json.dumps({'state':state,'robot_bounds':bounds})+'\n')
                evaluation_trace.flush()
            env.evaluation_observer=evaluation_observer
        def physics_observer():
            video.step()
            if acceptance_trace:
                acceptance_trace.write(json.dumps({'state':env.snapshot(),'peak_height_m':env.peak.height_m})+'\n')
                acceptance_trace.flush()
            motion_trace.write(json.dumps({'physics_tick':env.episode.physics_steps,
                'evaluation_tick':env.evaluation_steps,
                'peak_height_m':env.peak.height_m,
                'joints':{r.arm_name:env.robot_manager.get_joint(r)[0].tolist() for r in spatial.robots.values()}})+'\n')
            motion_trace.flush()
        env.physics_observer=physics_observer
        def observe(tag):
            wait_for_latest_cameras(env,min_passes=2)
            state=spatial.state() if args.mode=='stdio' else spatial.evaluator_state()
            images,sensors=rgb.capture(tag,env.capture_manager.step(),state)
            if args.audit_observation_boundary:
                from robotower.observation_audit import write_native_audit
                write_native_audit(spatial,args.output/'native_observation_audit.jsonl',tag)
                from robotower.sensor_audit import write_sensor_audit
                write_sensor_audit(rgb,sensors,args.output/'native_rgb_audit.jsonl',tag)
            return {'state':state,'images':images,'camera_calibration':sensors}
        def reply(d):print(json.dumps(d),file=replies,flush=True)
        ready={'event':'ready','instruction':INSTRUCTION,'budget':args.budget,
               'protocol':VERSION,'control_template':spatial.control(),
               'limits':{'act_wait_ticks':250,'gripper_ticks':250,'move_ticks':1000},**observe('initial')}
        record(ready)
        if args.mode=='stdio':
            reply(packet('ready',ready['state'],spatial.control(),ready['images'],ready['camera_calibration'],robot_model=spatial.feedback.public_model()))
        if args.mode=='preview':
            env.act(spatial.control(),250)
            result=observe('settled')
            (args.output/'preview.json').write_text(json.dumps(result,indent=2)+'\n')
        else:
            for line in sys.stdin:
                record({'event':'request_line','line':line.rstrip()})
                response=process_request(line,env.episode,spatial.execute)
                if env.episode.status!='running':
                    video.phase='evaluation'
                    evaluation=env.evaluate()
                    evaluation['termination']=env.episode.status
                    (args.output/'score.json').write_text(json.dumps(evaluation,indent=2)+'\n')
                    # Optional diagnostic tail never changes official score or peak.
                    if args.acceptance_tail:
                        video.phase='diagnostic_tail'
                        from robotower.native_acceptance import extend_evaluation_tail
                        extend_evaluation_tail(env)
                    # Scores stay in evaluator files, never in the agent reply.
                observed=observe(f'call_{env.episode.used:05d}')
                response=packet('result',observed['state'],spatial.control(),observed['images'],observed['camera_calibration'],response)
                record({**response,'event':'response'});reply(response)
                if env.episode.status!='running':break
    except BaseException as exc:
        details={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
        (args.output/'error.json').write_text(json.dumps(details,indent=2)+'\n')
        traceback.print_exc()
        raise
    finally:
        if env:
            env.episode.interrupt()
            (args.output/'episode.json').write_text(json.dumps({**asdict(env.episode),'evaluation_steps':env.evaluation_steps,'layout_id':args.layout,
                'standard_pilot':args.budget==100,'peak_height_m':env.peak.height_m,
                'submission_height_m':env.final_evaluation['submission_height_m'] if env.final_evaluation else None},indent=2)+'\n')
        if video:video.close()
        if motion_trace:motion_trace.close()
        if acceptance_trace:acceptance_trace.close()
        if evaluation_trace:evaluation_trace.close()
        journal.close()
        if env:env.close()
        # Persist error details before native framework shutdown; the parent
        # launcher validates artifacts as well as the subprocess exit code.
        app.close()

if __name__=='__main__':main()
