"""Pre-decision development screening, isolated from policy and control inputs."""
import math
import numpy as np

from .evaluation import stable, tilted, domino_tilted, clear
from .geometry import corners, rotation, xy_distance
from .evaluation import validate_frame

SETTLE_SECONDS = 3.


def minimum_settling_seconds(scene):
    # Historical rod recordings used a fixed 20 s acquisition.
    return 20. if scene.task == "rods" else SETTLE_SECONDS


def settling_seconds(scene):
    if scene.task == "rods" and scene.parameters.get("layout_version") == "compact-grip-crossed-rods-v6":
        return 60.
    return minimum_settling_seconds(scene)


def setup_failures(scene,frame):
    """Check game pieces whose location after settling determines a fair start."""
    p=scene.parameters
    if scene.task in ('tower', 'cantilever', 'rocker'):
        failures = []
        for body in scene.bodies:
            if body.role != 'material':
                continue
            points = corners(body, frame.poses[body.name])
            if abs(points[:, 2].min()) > .003:
                failures.append({'check': 'stock_starts_on_table', 'body': body.name})
            if scene.task == 'tower':
                low, high = p['build_zone']['xy_bounds_m']
                if np.all(points[:, :2].max(0) >= low) and np.all(points[:, :2].min(0) <= high):
                    failures.append({'check': 'empty_build_zone', 'body': body.name})
        return failures
    if scene.task == 'domino':
        return [{'check': 'fallen_domino_at_initial_break', 'body': name}
                for name in p['initially_fallen']
                if np.linalg.norm(np.subtract(frame.poses[name][:2], p['intact_poses'][name][:2])) > .015]
    if scene.task=='train':
        from .dynamic_evaluation import body_in_tray
        return [{'check':'unload_cargo_in_starting_wagon','body':name} for name in p['unload_cargo']
                if not body_in_tray(scene,frame,name,'wagon_unload',p['tray_inner_xy_m'])]
    if scene.task=='carry':
        from .dynamic_evaluation import ball_on_spoon
        if not ball_on_spoon(p,frame):return [{'check':'ball_on_starting_spoon','body':'ball_00'}]
    if scene.task=='grocery' and 'rim_nodes' in p:
        from .kraft_bag import mouth,opening_depth
        rim=mouth(scene,frame)
        if rim[:,2].min()<p['bag_rim_m']*.80 or not .005<opening_depth(rim,p['bag_inner_xy_m'][0])<p['minimum_open_gap_m']:
            return [{'check':'paper_sack_stands_with_folded_gussets','body':'bag'}]
    if scene.task=='bins':
        from .challenge_evaluation import angle
        if abs(angle(frame.poses['splitter']))>.035:
            return [{'check':'neutral_splitter','body':'splitter'}]
    if scene.task=='goalkeeper':
        error=np.subtract(frame.poses['ball_00'][:2],scene.mapping()['ball_00'].position[:2])
        if np.linalg.norm(error)>.002:return [{'check':'ball_at_certified_kick_spot','body':'ball_00'}]
    if scene.task=='catch':
        failures=[]
        for name in p['balls']:
            gate='gate_'+name.split('_')[-1]
            offset=np.subtract(frame.poses[name][:3],frame.poses[gate][:3])
            if not (abs(offset[0])<p['ball_radius_m'] and 0.<offset[1]<.03 and 0.<offset[2]<.04):
                failures.append({'check':'ball_at_own_release_gate','body':name})
        return failures
    return []


def screen(scene, frames, dt):
    """Reject invalid or already damaged setups; never certify manipulation.

    Stability, source-cell and upright tolerances reuse the development evaluator.
    This does not establish calibrated contact mechanics or native task acceptance.
    """
    if not frames or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Initialization needs continuous physics frames")
    times = np.asarray([f.t for f in frames])
    if not np.isfinite(times).all() or abs(times[0]) > 1e-8 or not np.allclose(np.diff(times), dt, atol=1e-7, rtol=0):
        raise ValueError("Initialization physics clock is discontinuous")
    required = minimum_settling_seconds(scene)
    if times[-1] < required - 1e-7:
        raise ValueError(f"Initialization requires {required:g} seconds of settling evidence")
    for frame in frames:
        validate_frame(scene, frame)
    tail = [f for f in frames if f.t >= times[-1] - 1. - 1e-7]
    failures = setup_failures(scene,frames[-1])
    def require(name, ok, body):
        if not ok:
            failures.append({"check": name, "body": body})

    for body in scene.bodies:
        if body.static:
            continue
        if scene.task=='rollers' and body.name.startswith('roller_'):
            # A circular roller has no square corners. Measure the actual axial
            # endpoints and radial support envelope under rotation about its axle.
            radius,length=body.parts[0].size
            centers=np.array([f.poses[body.name][:3] for f in tail])
            axes=np.array([rotation(f.poses[body.name][3:])[:,2] for f in tail])
            ends=np.stack([centers+axes*length/2,centers-axes*length/2],axis=1)
            require('settled_last_second',np.linalg.norm(np.ptp(ends,axis=0),axis=1).max()<=.002,body.name)
            bottom=centers[:,2]-np.abs(axes[:,2])*length/2-radius*np.sqrt(np.maximum(0,1-axes[:,2]**2))
            require('not_below_table',np.all(bottom>=-.003),body.name)
            continue
        require("settled_last_second", stable(body, tail), body.name)
        # Same 3 mm surface screen as the foundation native entry point.
        require("not_below_table", all(corners(body, f.poses[body.name])[:, 2].min() >= -.003 for f in tail), body.name)
        if scene.task in ('wipe', 'grocery', 'sweep'):
            require("household_robot_clearance", all(clear(body,f,margin=.001) for f in tail), body.name)
            if body.role=='paper':continue  # flexible shell is checked by the measured mouth above
            require("household_initial_position", all(
                np.linalg.norm(np.asarray(f.poses[body.name][:3])-body.position) <= .015
                for f in tail), body.name)
            # A tool that flips and then settles is still an invalid setup.
            # Spherical crumbs and fruit have no prescribed resting orientation.
            if not all(part.kind == 'sphere' for part in body.parts):
                require("household_initial_orientation", all(
                    abs(float(np.dot(f.poses[body.name][3:], body.q))) >= math.cos(math.radians(15)/2)
                    for f in tail), body.name)
        if scene.task == "jenga" and body.role == "material":
            expected_axis = rotation(body.q)[:, 0]
            require("initial_source_cell", all(np.linalg.norm(np.asarray(f.poses[body.name][:3]) - body.position) <= .004
                                                for f in tail), body.name)
            require("initial_orientation", all(not tilted(f.poses[body.name], 8)
                and abs(float(rotation(f.poses[body.name][3:])[:, 0] @ expected_axis)) >= math.cos(.08)
                for f in tail), body.name)
        if scene.task == "domino":
            fallen = body.name in scene.parameters["initially_fallen"]
            require("initial_domino_state", all(domino_tilted(f.poses[body.name]) if fallen
                else not domino_tilted(f.poses[body.name], 10) for f in tail), body.name)
            if not fallen:
                origin = scene.parameters["intact_poses"][body.name][:3]
                require("good_domino_not_relocated", all(np.linalg.norm(np.asarray(f.poses[body.name][:3]) - origin) <= .015
                                                         for f in tail), body.name)
        if scene.task == "rods":
            center = np.asarray(scene.parameters['container_center_xy_m'])
            if body.role == "ball":
                require("ball_still_loaded", all(f.poses[body.name][2] >= scene.parameters["loss_plane_z_m"]
                    and np.linalg.norm(np.asarray(f.poses[body.name][:2])-center)
                    <= scene.parameters['container_inner_radius_m'] for f in tail), body.name)
            elif body.role == "rod":
                require("rod_still_loaded", all(f.poses[body.name][2] >= scene.parameters["loss_plane_z_m"]
                    and xy_distance(body,f.poses[body.name],center)
                    <= scene.parameters['container_outer_radius_m'] for f in tail), body.name)
    return {"passed": not failures, "failures": failures, "frames": len(frames), "dt": dt,
            "settling_seconds": float(times[-1]), "stability_window_seconds": 1.,
            "status": "development_initialization_screen", "native_task_accepted": False}
