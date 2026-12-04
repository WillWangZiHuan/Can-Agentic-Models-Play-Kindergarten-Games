from copy import deepcopy
import itertools
import math
import numpy as np
import pytest
from agentbenchmark.household_scenes import build,NAMES
from agentbenchmark.household_evaluation import HouseholdState,audit,contained
from agentbenchmark.evaluation import Frame,Trace,evaluate
from agentbenchmark.geometry import box_gap,corners,obbs


def frame(scene,t=0):
    return Frame(t,{b.name:[*b.position,*b.q] for b in scene.bodies},[[[2,2,2],[3,3,3]]])


def open_bag_poses(scene):
    """Place the panels around an upright open sack for scoring tests."""
    from agentbenchmark.kraft_bag import WIDTH, DEPTH

    bodies = scene.mapping()
    origin = np.array(bodies['bag'].position)
    poses = {'bag': [*origin, *bodies['bag'].q]}
    for name in scene.parameters['paper_facets']:
        body = bodies[name]
        position = np.array(body.position)
        side = int(name.split('_')[2])
        # Spread opposing walls about the midline, leaving the base in place.
        fraction = (position[2] - origin[2]) / scene.parameters['bag_rim_m']
        if side in (0, 1, 4, 5):
            position[1] += np.sign(position[1] - origin[1]) * DEPTH * .40 * fraction
        else:
            position[0] += np.sign(position[0] - origin[0]) * WIDTH * .18 * fraction
        poses[name] = [*position, *body.q]
    return poses


def row(tick,pairs=(),events=()):return {'tick':tick,'monitor_ready':True,'pairs':list(pairs),'events':list(events)}


def grip(name):return [(name,'robot:/robot0/link7'),(name,'robot:/robot0/link8')]


def rim_grip(scene,f,rim=True):
    name,ends=next(iter(scene.parameters['rim_edges'].items()))
    from agentbenchmark.geometry import rotation
    point=np.array(f.poses[name][:3])+rotation(f.poses[name][3:])@np.mean(ends,axis=0)
    if not rim:point[2]-=.06
    point[2]+=.765
    events=[{'event':'persists','actors':[name,f'robot:/robot0/link{i}'],
             'colliders':[f'/World/Tabletop/{name}/shape_0',f'/World/robot0/link{i}/pad'],
             'actual_contact':True,'points':[{'position_world':point.tolist()}]} for i in (7,8)]
    return grip(name),events



@pytest.mark.parametrize('task',NAMES)
def test_scene_seed_geometry_mass_and_no_initial_reward(task):
    for seed in range(5):
        scene=build(task,seed)
        assert scene.to_dict()==build(task,seed).to_dict()
        assert len(scene.mapping())==len(scene.bodies)
        for b in scene.bodies:
            mass,com,I=b.mass_properties()
            assert mass>0 and np.isfinite(com).all() and np.linalg.eigvalsh(I).min()>0
            if b.name!='table':assert corners(b)[:,2].min()>=-.00001
        # All household objects start separately; containers initially empty.
        for a,b in itertools.combinations([b for b in scene.bodies if b.name!='table'],2):
            if {a.role,b.role}<={'paper','container'}:continue  # paper facets meet at bonded creases
            ca,cb=corners(a),corners(b)
            if np.all(np.maximum(ca.min(0),cb.min(0))<np.minimum(ca.max(0),cb.max(0))):
                # A stand can sit below an overhanging tool handle.
                assert all(box_gap(x,y)>=-1e-9 for x in obbs(a) for y in obbs(b)),(a.name,b.name)
    scene=build(task);trace=Trace([frame(scene,i*.1) for i in range(51)],2.,.1,'synthetic_fixture')
    contacts=audit(scene,trace,(row(i) for i in range(51)))
    assert evaluate(scene,trace,contacts)['score']==0
    with pytest.raises(ValueError,match='contact evidence'):evaluate(scene,trace)


def test_wiping_requires_grip_contact_motion_and_correct_height():
    scene=build('wipe');spot=scene.parameters['stains_xy_m'][0]
    for held,contact,height,moving,expected in [(True,True,.009,True,True),
        (False,True,.009,True,False),(True,False,.009,True,False),
        (True,True,.04,True,False),(True,True,.009,False,False)]:
        state=HouseholdState(scene,.004)
        for i in range(101):
            f=frame(scene,i*.004);f.poses['cloth']=[spot[0]+(.008*math.sin(i*.2) if moving else 0),spot[1],height,1,0,0,0]
            pairs=(grip('cloth') if held else [])+([('cloth','table')] if contact else [])
            state.update(f,row(i,pairs))
        assert (0 in state.report()['cleaned_cells']) is expected


def test_all_stain_patches_have_flat_wiping_clearance_from_static_tray():
    scene=build('wipe');tray=corners(scene.mapping()['staging_tray'])
    half=np.array(scene.parameters['cloth_half_xy_m'])+np.array([.020,.012])
    for center in scene.parameters['stain_centers_xy_m']:
        low,high=np.array(center)-half,np.array(center)+half
        assert np.any(np.maximum(low,tray[:,:2].min(0))>=np.minimum(high,tray[:,:2].max(0)))


def test_wiping_terminal_tail_and_hover_do_not_add_cleaning():
    scene=build('wipe');state=HouseholdState(scene,.004);spot=scene.parameters['stains_xy_m'][0]
    for i in range(101):
        f=frame(scene,i*.004);f.poses['cloth']=[spot[0]+.008*math.sin(i*.2),spot[1],.009,1,0,0,0]
        state.update(f,row(i,grip('cloth')+[('cloth','table')]),decision=False)
    assert not state.report()['cleaned_cells']


def test_staging_requires_real_tray_contact_and_restoration():
    scene=build('wipe');state=HouseholdState(scene,.1);f=frame(scene)
    f.poses['mug']=[0.,-.38,.004,1,0,0,0]
    state.update(f,row(0));assert not state.staged
    state.update(f,row(1,[('mug','fixture:/World/Tabletop/staging_tray')]));assert state.staged=={'mug'}
    trace=Trace([frame(scene,i*.1) for i in range(51)],2.,.1,'synthetic_fixture')
    c=state.report();c['cleaned_cells']=list(range(len(scene.parameters['stains_xy_m'])))
    assert evaluate(scene,trace,c)['score']==pytest.approx(1/3)
    for f in trace.frames:f.poses['mug'][0]+=.08
    assert evaluate(scene,trace,c)['score']==0


def test_egg_damage_latches_and_floor_support_does_not_crush():
    scene=build('grocery');f=frame(scene)
    def event(z,impulse):return {'event':'persists','actual_contact':True,'actors':['eggs','milk'],
        'points':[{'impulse_Ns':[0,0,impulse],'position_world':[0,0,.765+z],'normal_world':[0,0,1]}]}
    state=HouseholdState(scene,.004)
    for i in range(50):state.update(f,row(i,events=[event(.001,.02)]))
    assert not state.egg_broken
    for i in range(50,90):state.update(f,row(i,events=[event(.038,.02)]))
    assert state.egg_broken
    state.update(f,row(90));assert state.egg_broken
    impact=HouseholdState(scene,.004);impact.update(f,row(0,events=[event(.001,.13)]));assert impact.egg_broken


def test_bag_requires_actual_rim_pinch_no_cargo_support_and_duration():
    scene=build('grocery')
    for rim,support,ok in [(True,False,True),(False,False,False),(True,True,False)]:
        state=HouseholdState(scene,.1)
        for i in range(21):
            f=frame(scene,i*.1)
            for b in scene.bodies:
                if b.name=='bag' or b.role=='paper':f.poses[b.name][2]+=.081
            pairs,events=rim_grip(scene,f,rim)
            if support:pairs.append(('milk','robot:/robot1/link7'))
            state.update(f,row(i,pairs,events))
        assert (state.report()['final_lift_seconds']>=1.) is ok


def test_bag_containment_uses_whole_body_and_open_top():
    scene=build('grocery');f=frame(scene);p=scene.parameters
    f.poses['milk']=[*scene.mapping()['bag'].position[:2],.049,1,0,0,0]
    assert contained(scene,f,'milk','bag',p['bag_inner_xy_m'],.003,.145)
    f.poses['milk'][0]+=.11
    assert not contained(scene,f,'milk','bag',p['bag_inner_xy_m'],.003,.145)
    f.poses['milk']=[*scene.mapping()['bag'].position[:2],.2,1,0,0,0]
    assert not contained(scene,f,'milk','bag',p['bag_inner_xy_m'],.003,.145)


def test_sweep_requires_brush_then_held_pan_and_final_bin():
    scene=build('sweep');scene.parameters.pop('sweep_transport_protocol')
    state=HouseholdState(scene,.1);f=frame(scene)
    name='crumb_00';f.poses[name]=[.13,-.17,.006,1,0,0,0]
    state.update(f,row(0,[('brush',name)]+grip('brush')))
    state.update(f,row(1,[('dustpan',name)]));assert name not in state.pan_collected
    state.update(f,row(2,[('dustpan',name)]+grip('dustpan')));assert name in state.pan_collected
    trace=Trace([frame(scene,i*.1) for i in range(51)],2.,.1,'synthetic_fixture')
    for f in trace.frames:f.poses[name]=[.35,-.20,.009,1,0,0,0]
    assert evaluate(scene,trace,state.report())['score']==1
    for f in trace.frames:f.poses[name][2]=-.1
    assert evaluate(scene,trace,state.report())['score']==0
    state.update(f,row(3,[(name,'robot:/robot0/link7')]))
    assert state.report()['violations'][0]['rule']=='direct_debris_hand_contact'


@pytest.mark.parametrize('task',NAMES)
def test_household_export_keeps_collision_and_visible_details(tmp_path,task):
    from pathlib import Path
    from pxr import Sdf,Usd,UsdGeom,UsdPhysics
    from agentbenchmark.household_assets import write_household_scene
    scene=build(task);path=tmp_path/(task+'.usda');write_household_scene(scene,path);stage=Usd.Stage.Open(str(path))
    colliders=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    disabled={str(p.GetPath()) for p in colliders if not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()}
    sheets = {f'/World/{name}/sheet_collider' for name in scene.parameters.get('paper_facets', {})}
    debris = {f'/World/{name}/shape_0' for name in scene.parameters.get('debris_visual_hulls', ())}
    assert disabled == debris | sheets
    assert len(colliders)-len(disabled)==sum(len(b.parts) for b in scene.bodies)
    textured_meshes=0
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetTypeName()==Sdf.ValueTypeNames.Asset:
                value=attr.Get()
                if value and value.path.endswith(('.png','.jpg')):
                    assert value.resolvedPath and Path(value.resolvedPath).is_file()
        if prim.IsA(UsdGeom.Mesh):
            geometry=UsdGeom.Mesh(prim)
            uv=UsdGeom.PrimvarsAPI(geometry).GetPrimvar('st')
            if uv:
                assert len(uv.Get())==len(geometry.GetPointsAttr().Get())
                assert np.isfinite(uv.Get()).all()
                textured_meshes+=1
    assert textured_meshes>0
    if task=='wipe':
        from PIL import Image
        from agentbenchmark.appearance import ASSETS
        alpha=np.asarray(Image.open(ASSETS/'household_coffee.png'))[:,:,3]
        for i in range(len(scene.parameters['stains_xy_m'])):
            prim=stage.GetPrimAtPath(f'/World/stains/cell_{i}')
            uv=np.array(UsdGeom.PrimvarsAPI(prim).GetPrimvar('st').Get())
            lo,hi=uv.min(0),uv.max(0)
            region=alpha[int((1-hi[1])*len(alpha)):int((1-lo[1])*len(alpha)),
                         int(lo[0]*alpha.shape[1]):int(hi[0]*alpha.shape[1])]
            assert region.size and region.mean()>=12, 'Invisible padding must not count as dirt'
    if task=='grocery':
        assert stage.GetPrimAtPath('/World/eggs/damage').GetAttribute('visibility').Get()=='invisible'
        for body in scene.bodies:
            mat = stage.GetPrimAtPath('/World/' + body.name + '/Material')
            stiffness = mat.GetAttribute('physxMaterial:compliantContactStiffness')
            damping = mat.GetAttribute('physxMaterial:compliantContactDamping')
            prim = stage.GetPrimAtPath('/World/' + body.name)
            impulse = prim.GetAttribute('physxRigidBody:maxContactImpulse')
            if body.role == 'paper':
                assert stiffness.Get() == 800. and damping.Get() == 8.
                assert impulse.Get() == pytest.approx(.012)
                assert prim.GetAttribute('physxRigidBody:maxDepenetrationVelocity').Get() == .5
                assert mat.GetAttribute('physics:dynamicFriction').Get() == pytest.approx(.35)
            else:
                assert not stiffness or not stiffness.HasAuthoredValueOpinion()
                assert not damping or not damping.HasAuthoredValueOpinion()
                if body.name == 'bag':
                    assert impulse.Get() == pytest.approx(.025)
                else:
                    assert not impulse or not impulse.HasAuthoredValueOpinion()
        # These two tips share a sewn vertex; they only collide after a deep fold.
        tip = stage.GetPrimAtPath('/World/paper_0_2_0/shape_5')
        targets = {str(v) for v in tip.GetRelationship('physics:filteredPairs').GetTargets()}
        assert '/World/paper_1_3_0/shape_0' in targets
        assert '/World/paper_1_3_0/shape_3' not in targets
        position,velocity=scene.parameters['paper_solver_iterations']
        for name in scene.parameters['paper_facets']:
            prim=stage.GetPrimAtPath('/World/'+name)
            assert prim.GetAttribute('physxRigidBody:solverPositionIterationCount').Get()==position
            assert prim.GetAttribute('physxRigidBody:solverVelocityIterationCount').Get()==velocity
        assert stage.GetPrimAtPath('/World/can').GetAttribute('physxRigidBody:solverPositionIterationCount').Get()==16
        pairs=scene.parameters['shared_corner_collision_pairs']
        assert len(pairs)==16
        for first,second in pairs:
            assert first.startswith('paper_') and second.startswith('paper_')
            prim=stage.GetPrimAtPath('/World/'+first)
            assert '/World/'+second in [str(p) for p in prim.GetRelationship('physics:filteredPairs').GetTargets()]
    if task=='sweep':
        assert stage.GetPrimAtPath('/World/brush/shape_61')
        assert not stage.GetPrimAtPath('/World/brush/shape_62')
        rest=scene.mapping()['brush_rest']
        assert rest.static
        assert stage.GetPrimAtPath('/World/brush_rest/shape_0').GetAttribute('visibility').Get()=='invisible'
        mesh=UsdGeom.Mesh.Get(stage,'/World/brush_rest/rebuilt/block')
        points=np.asarray(mesh.GetPointsAttr().Get())
        assert np.allclose(points.min(axis=0),-np.asarray(rest.parts[0].size)/2)
        assert np.allclose(points.max(axis=0),np.asarray(rest.parts[0].size)/2)


def test_contact_gaps_rejected():
    scene=build('sweep');state=HouseholdState(scene,.004)
    with pytest.raises(ValueError,match='coverage'):state.update(frame(scene),row(1))


@pytest.mark.parametrize('task',NAMES)
def test_household_full_session_roundtrip_and_no_truth_in_observation(tmp_path,task):
    import importlib.util,json
    from pathlib import Path
    from agentbenchmark.session import Session
    path=Path(__file__).with_name('test_session.py')
    spec=importlib.util.spec_from_file_location('household_session_fixture',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    backend=module.PhysicsFixture('tower');backend.task_scene=build(task)
    backend.poses={b.name:[*b.position,*b.q] for b in backend.task_scene.bodies}
    backend.audit_contacts=lambda trace:audit(backend.task_scene,trace,backend.contacts)
    replies=[];session=Session(backend,tmp_path,'synthetic_fixture',replies.append)
    try:
        session.start();session.request('{"op":"wait","physics_steps":1}')
        session.request('{"op":"submit","reason":"test lifecycle"}')
        assert session.completed
    finally:session.close()
    assert json.loads((tmp_path/'score.json').read_text())['score']==0
    assert json.loads((tmp_path/'episode.json').read_text())['recording_completed']
    for response in replies:
        assert not {'object_poses','cleaned_cells','egg_broken','score','contact_audit'}&set(response)
        assert not {'object_poses','cleaned_cells','egg_broken','score','contact_audit'}&set(response['state'])


def test_initialization_rejects_settled_but_flipped_or_relocated_tools():
    from agentbenchmark.initialization import screen
    scene=build('sweep')
    frames=[frame(scene,i*.1) for i in range(31)]
    assert screen(scene,frames,.1)['passed']
    for f in frames:
        f.poses['brush'][2]=.044
        f.poses['brush'][3:]=[0,0,1,0]
    failed=screen(scene,frames,.1)
    assert {'check':'household_initial_orientation','body':'brush'} in failed['failures']
    for f in frames:
        f.poses['brush']=[*scene.mapping()['brush'].position,1,0,0,0]
        f.poses['brush'][0]+=.10
    assert {'check':'household_initial_position','body':'brush'} in screen(scene,frames,.1)['failures']
    pan=corners(scene.mapping()['dustpan'])
    for f in frames:
        f.poses['brush']=[*scene.mapping()['brush'].position,1,0,0,0]
        f.robot_boxes=[[pan.min(axis=0).tolist(),pan.max(axis=0).tolist()]]
    assert {'check':'household_robot_clearance','body':'dustpan'} in screen(scene,frames,.1)['failures']


def test_wipe_terminal_requires_releasing_cloth_even_after_restoring_dishes():
    scene=build('wipe');trace=Trace([frame(scene,i*.1) for i in range(51)],2.,.1,'synthetic_fixture')
    c=HouseholdState(scene,.1).report()
    c['staged_items']=scene.parameters['items']
    c['cleaned_cells']=list(range(len(scene.parameters['stains_xy_m'])))
    assert evaluate(scene,trace,c)['success']
    cloth=scene.mapping()['cloth'];lo,hi=corners(cloth).min(axis=0),corners(cloth).max(axis=0)
    for f in trace.frames:f.robot_boxes=[[lo.tolist(),hi.tolist()]]
    result=evaluate(scene,trace,c)
    assert result['score']==0 and not result['cloth_released'] and not result['success']


def test_round_plate_yaw_is_unobservable_but_tilt_and_mug_handle_direction_matter():
    from agentbenchmark.geometry import quat
    scene=build('wipe');trace=Trace([frame(scene,i*.1) for i in range(51)],2.,.1,'synthetic_fixture')
    c=HouseholdState(scene,.1).report();c['staged_items']=scene.parameters['items']
    c['cleaned_cells']=list(range(len(scene.parameters['stains_xy_m'])))
    for f in trace.frames:f.poses['plate'][3:]=quat((0,0,1),math.pi/2)
    assert evaluate(scene,trace,c)['success']
    for f in trace.frames:f.poses['plate'][3:]=quat((1,0,0),math.pi/4)
    assert 'plate' not in evaluate(scene,trace,c)['restored']
    for f in trace.frames:f.poses['mug'][3:]=quat((0,0,1),math.pi/2)
    assert 'mug' not in evaluate(scene,trace,c)['restored']


def test_offline_cli_requires_complete_household_contact_record(tmp_path):
    import gzip,json,subprocess,sys
    from dataclasses import asdict
    from pathlib import Path
    scene=build('wipe');frames=[frame(scene,i*.1) for i in range(51)]
    scene_path=tmp_path/'scene.json';trace_path=tmp_path/'trace.json';contacts=tmp_path/'contacts.jsonl.gz';out=tmp_path/'score.json'
    scene_path.write_text(json.dumps(scene.to_dict()))
    trace_path.write_text(json.dumps({'schema':'tabletop-trace-v1','frames':[asdict(f) for f in frames],
                                     'decision_end':2.,'dt':.1,'source':'synthetic_fixture'}))
    script=Path(__file__).resolve().parents[1]/'scripts/evaluate_trace.py'
    command=[sys.executable,str(script),'--scene',str(scene_path),'--trace',str(trace_path),'--output',str(out)]
    missing=subprocess.run(command,capture_output=True,text=True)
    assert missing.returncode==2 and 'require --contacts' in missing.stderr and not out.exists()
    with gzip.open(contacts,'wt') as stream:
        for i in range(51):stream.write(json.dumps(row(i))+'\n')
    complete=subprocess.run(command+['--contacts',str(contacts)],capture_output=True,text=True)
    assert complete.returncode==0,complete.stderr
    assert json.loads(out.read_text())['score']==0
    out.unlink()
    with gzip.open(contacts,'wt') as stream:stream.write(json.dumps(row(0))+'\n')
    incomplete=subprocess.run(command+['--contacts',str(contacts)],capture_output=True,text=True)
    assert incomplete.returncode!=0 and 'Missing contact frames' in incomplete.stderr and not out.exists()


@pytest.mark.parametrize('hand,open_mouth,expected',[(True,True,5),(False,True,0),(True,False,0)])
def test_kraft_bag_top_entry_and_two_layer_pack(hand,open_mouth,expected):
    scene=build('grocery')
    p=scene.parameters
    origins={'milk':(-.039,.025,.047),'can':(.039,.025,.031),
             'apple':(-.039,-.025,.027),'pasta':(.034,-.028,.047),'eggs':(0.,0.,.1105)}
    # Actual oriented collision envelopes at rest. The carton bridges the milk and pasta.
    base=np.array(scene.mapping()['bag'].position)
    placed=frame(scene)
    for n,xyz in origins.items():placed.poses[n][:3]=(base+xyz).tolist()
    for n in origins:
        assert contained(scene,placed,n,'bag',p['bag_inner_xy_m'],p['bag_floor_m'],p['bag_rim_m'])
    for a,b in itertools.combinations(origins,2):
        ca=corners(scene.mapping()[a],placed.poses[a]);cb=corners(scene.mapping()[b],placed.poses[b])
        assert np.any(np.minimum(ca.max(0),cb.max(0))-np.maximum(ca.min(0),cb.min(0))<1e-7)
    spread=open_bag_poses(scene)
    packed={**spread, **{n: placed.poses[n].copy() for n in origins}}
    trace=Trace([],4.,.1,'synthetic_fixture')
    rows=[]
    for i in range(71):
        f=frame(scene,i*.1)
        name=next(iter(p['rim_edges']))
        pairs=[('robot:/robot1/link7',name)] if hand and i<34 else []
        if open_mouth and i>=1:
            f.poses.update({n:q.copy() for n,q in spread.items()})
        for j,n in enumerate(p['items']):
            step=i-(2+j*6)
            if 0<=step<=4:
                # The carton enters end-on and is laid flat before lift.
                q=(.5,-.5,.5,.5) if n=='eggs' else (1,0,0,0)
                f.poses[n]=[*(base+[0.,0.,[.26,.22,.19,.16,.127][step]]),*q]
            elif step>=5:f.poses[n]=packed[n].copy()
        events=[]
        if i>=34:
            for n,pose in packed.items():
                if open_mouth or n in p['items']:f.poses[n]=pose.copy()
                f.poses[n][2]+=.081
            held,events=rim_grip(scene,f)
            pairs+=held
        trace.frames.append(f);rows.append(row(i,pairs,events))
    audit_result=audit(scene,trace,rows)
    assert audit_result['hand_opened'] is (hand and open_mouth)
    assert len(audit_result['entered_through_open_mouth'])==expected
    assert evaluate(scene,trace,audit_result)['score']==expected


def test_spread_fingers_touching_separate_rim_edges_do_not_pinch():
    scene=build('grocery');f=frame(scene);state=HouseholdState(scene,.1)
    for name in ['bag',*scene.parameters['paper_facets']]:f.poses[name][2]+=.08
    pairs,events=rim_grip(scene,f)
    # Move the second contact along the same long exposed edge, away from the opposing finger.
    ends=next(iter(scene.parameters['rim_edges'].values()))
    along=np.subtract(*ends);along/=np.linalg.norm(along)
    point=events[1]['points'][0]['position_world']
    events[1]['points'][0]['position_world']=(point+.025*along).tolist()
    for i in range(20):state.update(f,row(i,pairs,events))
    assert state.report()['final_lift_seconds']==0
