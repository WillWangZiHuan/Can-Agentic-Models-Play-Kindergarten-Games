"""Inspect plan by default. --execute explicitly starts a passive Isaac scene.

This entry tests asset loading and records native state. It has no robot/policy
interface and is NOT a six-task execution or gameplay acceptance entry.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'foundation/RoboTower/src'),str(ROOT/'foundation/RoboDojo/third_party/curobo')]


def native_launch_config(headless):
    from robotower.cli import inspect_runtime
    from robotower.gpu_binding import allocated_renderer
    runtime=inspect_runtime(ROOT/'foundation/RoboDojo')
    if not runtime['passed']:
        raise RuntimeError('Pinned runtime preflight failed: '+json.dumps(runtime))
    binding=allocated_renderer()
    # Isaac Sim 5.1 SimulationApp configuration: CUDA ordinal 0 is the sole
    # Slurm-visible device; rendering uses its independently matched Vulkan ordinal.
    config={'headless':headless,'active_gpu':binding['vulkan_renderer_ordinal'],
            'physics_gpu':0,'multi_gpu':False,'max_gpu_count':1,
            'limit_cpu_threads':int(os.environ.get('SLURM_CPUS_PER_TASK',8))}
    return config,{'runtime':runtime,'gpu_binding':binding}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--seconds',type=float,default=5.)
    p.add_argument('--dt',type=float,choices=[.004,.002],default=.004)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--headless',action='store_true')
    args=p.parse_args()
    from agentbenchmark.export import read_scene
    import math
    if not math.isfinite(args.seconds) or not 1<=args.seconds<=120:p.error('--seconds must be 1..120')
    asset=args.scene.resolve()
    if asset.suffix!='.usda' or not asset.is_file():p.error('--scene must be an exported USDA')
    scene=read_scene(asset.with_suffix('.json'))
    plan={'task':scene.task,'asset':str(asset),'asset_sha256':hashlib.sha256(asset.read_bytes()).hexdigest(),
          'seconds':args.seconds,'dt':args.dt,'scope':'passive asset loading; no robot or policy; no gameplay scoring',
          'render_during_physics':False,
          'native_physics_started':False,'native_task_accepted':False}
    if not args.execute:
        print(json.dumps(plan,ensure_ascii=False,indent=2));return 0
    if args.output is None:p.error('--output is required with --execute')
    args.output.mkdir(parents=True,exist_ok=False)
    app=None
    report=dict(plan);report['recording_completed']=False
    try:
        config,preflight=native_launch_config(args.headless)
        report.update(preflight)
        from isaacsim import SimulationApp
        app=SimulationApp(config)
        import numpy as np
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleRigidPrim
        from isaacsim.core.utils.stage import open_stage
        open_stage(str(asset))
        world=World(physics_dt=args.dt,rendering_dt=args.dt,stage_units_in_meters=1.,
                    backend='numpy',physics_prim_path='/World/Physics')
        views={}
        for b in scene.bodies:
            if not b.static:
                views[b.name]=world.scene.add(SingleRigidPrim('/World/'+b.name,name=b.name))
        world.reset()
        report['native_physics_started']=True
        with (args.output/'passive_frames.jsonl').open('w') as log:
            for step in range(round(args.seconds/args.dt)+1):
                # This probe records rigid-body states only, with no camera products.
                if step:world.step(render=False)
                poses={}
                for n,v in views.items():
                    pos,q=v.get_world_pose()
                    a=np.r_[np.asarray(pos),np.asarray(q)]
                    if not np.isfinite(a).all():raise RuntimeError(f'Nonfinite pose: {n}')
                    poses[n]=a.tolist()
                log.write(json.dumps({'step':step,'t':step*args.dt,'poses':poses})+'\n')
        report['recording_completed']=True
        report['frames']=round(args.seconds/args.dt)+1
        report['trace_sha256']=hashlib.sha256((args.output/'passive_frames.jsonl').read_bytes()).hexdigest()
    except Exception as exc:
        report['error']={'type':type(exc).__name__,'message':str(exc)}
        raise
    finally:
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        if app is not None:app.close()
    return 0


if __name__=='__main__':raise SystemExit(main())
