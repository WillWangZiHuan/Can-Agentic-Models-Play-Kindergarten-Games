"""Six explicit development scenes. Source snapshots are read, never modified."""
from pathlib import Path
import math
import random
from .geometry import Body, Part, Scene, quat

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'tower': 'Tower building', 'jenga': 'Block extraction', 'cantilever': 'Cantilever building',
         'rods': 'Rod withdrawal', 'rocker': 'Rocker loading', 'domino': 'Domino repair'}


def box(name, size, pos, **kwargs): return Body(name, [Part('box', size)], pos, **kwargs)


def table():
    return box('table', (1.4, 1.1, .05), (0., -.05, -.025), static=True,
               role='fixture', color=(.82, .83, .83), friction=.8)


# Linear RGB wood stains. The order separates neighbouring supply pieces.
WOOD_STAINS = ((.72,.035,.025),(.025,.32,.72),(.91,.48,.025),(.025,.45,.19),
               (.45,.09,.56),(.028,.53,.55),(.95,.22,.045),(.19,.15,.62),
               (.58,.68,.045),(.72,.20,.39),(.23,.095,.045))


def tower():
    from copy import deepcopy
    from .tower_zone import BUILD_ZONE
    from robotower import materials
    from robotower.layouts import inventory
    bodies = [table()]
    supply = {
        'block_0': (-.24, -.29), 'block_1': (-.24, -.17),
        'block_2': (.24, -.29), 'block_3': (.24, -.17),
        'ell_0': (-.40, -.24), 'ell_1': (.40, -.24),
        'plate_0': (-.42, -.07), 'plate_1': (.42, -.07),
        'bar_0': (-.27, .025), 'bar_1': (.27, .025),
        'tee_0': (0., .035),
    }
    for name, kind, xy in inventory(0):
        # Supplies surround three sides; the near edge remains open to the arms.
        xy = supply[name]
        parts = [Part('box', b.size, b.center) for b in materials.shape(kind)]
        bodies.append(Body(name, parts, (*xy, .002), density=materials.DENSITY,
                           color=WOOD_STAINS[len(bodies)-1]))
    return Scene('tower', NAMES['tower'], bodies, {'source_material_version': materials.MATERIAL_VERSION,
                  'source': 'foundation/RoboTower/src/robotower/materials.py',
                  'layout_id': 'front-central-surround-v2', 'build_zone': deepcopy(BUILD_ZONE)})


def jenga():
    from . import jenga_layout as j
    bodies = [table()]
    for entry in j.layout():
        kind = entry['kind']
        bodies.append(Body(entry['name'], [Part('box', p.size, p.center) for p in j.SHAPES[kind]],
                           tuple(entry['position']), tuple(entry['orientation_wxyz']),
                           density=j.describe(kind)['density_kg_m3'], friction=j.FRICTION,
                           role='tool' if kind == 'pusher' else 'material'))
    return Scene('jenga', NAMES['jenga'], bodies, {'layers': 18, 'size_m': list(j.BLOCK_SIZE),
                 'center_xy_m': list(j.CENTER), 'gap_m': j.GAP, 'source_version': j.VERSION})


def cantilever():
    size = (.16, .04, .02)
    bodies = [table(), box('start_board', (.18, .16, .025), (-.16, -.16, .0125),
                          static=True, role='support', color=(.35, .40, .46))]
    for i in range(10):
        x = -.43 + (i % 5)*.19
        y = -.36 + (i//5)*.08
        bodies.append(box(f'wood_{i:02d}', size, (x, y, size[2]/2+.001), color=WOOD_STAINS[i]))
    return Scene('cantilever', NAMES['cantilever'], bodies, {'block_size_m': size, 'count': 10,
                 'support': 'start_board', 'edge_x_m': -.07, 'direction': '+X',
                 'target_overhang_m': .12, 'layout_version': 'cantilever-target120-v2',
                 'temporary_bimanual_support': True, 'dimensions_validated_native': False})


def domino(breaks=3, *, seed=0):
    if breaks not in (2, 3): raise ValueError('Use two or three broken regions')
    size = (.012, .03, .06)  # thickness along propagation, width, upright height
    count, radius, center_y = 20, .14, -.20
    pitch = 2*math.pi*radius/(count-1)
    broken = [4, 10, 15] if breaks == 3 else [4, 15]
    if seed:
        rng=random.Random(seed)
        broken=[i+rng.choice((-1,0,1)) for i in broken]
    bodies = [table()]; intact = {}
    for i in range(count):
        # Two opposite semicircles meet with the same tangent at their join.
        # Equal arc spacing and tangent-facing tiles preserve local propagation.
        travel = i*2*math.pi/(count-1)
        if travel <= math.pi:
            theta = math.pi-travel
            x = -radius+radius*math.cos(theta)
            angle = theta-math.pi/2
        else:
            theta = travel
            x = radius+radius*math.cos(theta)
            angle = theta+math.pi/2
        y = center_y+radius*math.sin(theta)
        q = quat((0, 0, 1), angle)
        position = (x, y, size[2]/2+.0005)
        intact[f'domino_{i:02d}'] = [*position, *q]
        if i in broken:
            # Fallen at its original break, not staged in a remote supply area.
            # Local long upright axis now along X. x/y are unchanged.
            position = (x, y, size[0]/2+.0005)
            # Compose yaw with 90-degree Y rotation via explicit quaternion multiplication.
            w, _, _, z = q
            t = math.sqrt(.5)
            q = (w*t, -z*t, w*t, z*t)
        bodies.append(box(f'domino_{i:02d}', size, position, q=q,
                          color=(.72, .44, .18) if i in broken else (.25, .40, .52)))
    return Scene('domino', NAMES['domino'], bodies, {'size_m': size, 'pitch_m': pitch,
                 'count': count, 'route': 's_curve', 'layout_version': 's-curve-20-v1',
                 'curve_radius_m': radius, 'center_xy_m': [0., center_y],
                 'spacing_definition': 'equal arc length along two tangent semicircles',
                 'initially_fallen': [f'domino_{i:02d}' for i in broken],
                 'order': [f'domino_{i:02d}' for i in range(count)], 'intact_poses': intact,
                 'trigger': 'first_tile_only_after_repair_and_release',
                 'native_propagation_validated': False})


def rods():
    bodies = [table()]
    center = (0., -.12)
    inner, outer, segments = .080, .086, 192
    # Closely spaced crossing layers give balls support across rod directions,
    # rather than long free-rolling channels between parallel top-layer rods.
    rod_lines = []
    for layer, angle in enumerate((0., math.pi/3, 2*math.pi/3)):
        u = (math.cos(angle), math.sin(angle))
        normal = (-u[1], u[0])
        for offset in (-.051, -.017, .017, .051):
            z = .125 + .010 * layer
            rod_lines.append((u, normal, offset, z))
            pos = (center[0]+normal[0]*offset, center[1]+normal[1]*offset, z)
            parts = [Part('cylinder', (.004, .20)),
                     Part('cylinder', (.007,.025), (0,0,-.1125))]
            bodies.append(Body(f'rod_{len(rod_lines)-1:02d}', parts, pos,
                quat((-u[1],u[0],0), math.pi/2), density=600, role='rod', color=(.76,.54,.22)))
    # Fine tangent panels form the round wall. Omit the actual aperture bands;
    # a solid cylinder collider would silently seal every rod hole.
    panels = []
    radius = (inner+outer)/2
    width = 2*outer*math.tan(math.pi/segments)
    for i in range(segments):
        angle = 2*math.pi*i/segments
        radial = (math.cos(angle), math.sin(angle))
        tangent = (-radial[1], radial[0])
        xy = (radius*radial[0], radius*radial[1])
        holes = []
        for _, normal, offset, z in rod_lines:
            distance = abs(normal[0]*xy[0]+normal[1]*xy[1]-offset)
            half_span = (width/2*abs(normal[0]*tangent[0]+normal[1]*tangent[1])
                         +(outer-inner)/2*abs(normal[0]*radial[0]+normal[1]*radial[1]))
            if distance <= half_span+.0045:
                holes.append((z-.005,z+.005))
        cursor = .04
        for lo, hi in sorted(holes)+[(.25,.25)]:
            if lo > cursor:
                panels.append(Part('box', (width,outer-inner,lo-cursor),
                    (*xy,(lo+cursor)/2), quat((0,0,1),angle+math.pi/2)))
            cursor = max(cursor,hi)
    bodies.append(Body('wall_tube', panels, (*center,0), static=True,
                       role='fixture', color=(.64,.74,.78)))
    bodies.append(Body('catch_floor', [Part('cylinder',(.10,.008))], (*center,.014),
                       static=True, role='fixture', color=(.4,.45,.5)))
    for i in range(6):
        pos = (center[0]+(i%3-1)*.035, center[1]+(i//3-.5)*.036, .195)
        bodies.append(Body(f'ball_{i:02d}', [Part('sphere', (.016,))], pos, density=1000,
                           role='ball', color=(.70,.25,.2)))
    return Scene('rods', NAMES['rods'], bodies, {'initial_rods':12, 'initial_balls':6,
                 'container_center_xy_m':center, 'container_inner_radius_m':inner,
                 'container_outer_radius_m':outer, 'wall_segments':segments,
                 'aperture_axis_clearance_m':.0045, 'aperture_height_m':.010,
                 'rod_angles_degrees':[0,60,120], 'rod_heights_m':[.125,.135,.145],
                 'shaft_length_m':.20, 'handle_axis_offset_m':-.1125,
                 'loss_plane_z_m': .10, 'loss_radial_margin_m':.02,
                 'score': 'removed_rods * (initial_balls - cumulative_lost_balls) / initial_balls',
                 'score_user_confirmed':True, 'initial_settling_pending':True,
                 'layout_version':'compact-grip-crossed-rods-v6',
                 'wall_visual_style':'clear-cylindrical-wall-v1'})


def rocker():
    bodies = [table()]
    # Fixed frame outside the usable deck; pivot along Y, above empty COM.
    bodies += [box(f'post_{i}', (.025,.025,.182), (0,y,.091), static=True, role='fixture', color=(.35,.4,.45))
               for i,y in enumerate((-.155,.035))]
    # Keep the deck top clear. A rigid underslung weight keeps the passive COM
    # below the edge pivot after removing the tall suspension arms.
    parts = [Part('box', (.28,.16,.016)),
             Part('box', (.18,.10,.055), (0,0,-.0355))]
    bodies.append(Body('deck', parts, (0.,-.06,.19), density=800, role='support', color=(.54,.64,.67)))
    colors = [(.82,.12,.10), (.10,.35,.82), (.95,.62,.05),
              (.12,.60,.28), (.60,.22,.75), (.04,.68,.72),
              (.95,.32,.07), (.87,.22,.51), (.47,.66,.08),
              (.12,.20,.45), (.48,.24,.12), (.25,.28,.31)]
    for i, color in enumerate(colors):
        dims = [(.035,.035,.035),(.07,.03,.025),(.065,.045,.012)][i%3]
        side = -1 if i < 6 else 1
        x = side * (.32-(i%3)*.12)
        y = -.35+((i%6)//3)*.07
        bodies.append(box(f'cargo_{i}', dims, (x, y, dims[2]/2+.001), density=800, color=color))
    return Scene('rocker', NAMES['rocker'], bodies, {'support':'deck', 'cargo_count':len(colors),
                  'layout_version':'underside-frame-twelve-colored-cargo-v4',
                  'fall_plane_z_m': .12, 'passive_damping_Nms_per_rad': .002,
                  'damping_native_pending': True, 'empty_pivot_height_above_body_origin_m':-.009},
                 [{'name':'swing', 'body':'deck', 'axis':'Y', 'world_anchor':(0.,-.06,.181),
                   'local_anchor':(0.,0.,-.009), 'motor':False}])


def build(task,seed=0):
    if type(seed) is not int or seed<0:
        raise ValueError('Seed must be a nonnegative integer')
    if task=='domino':
        scene=domino(seed=seed)
    else:
        scene={'tower':tower,'jenga':jenga,'cantilever':cantilever,'rods':rods,'rocker':rocker}[task]()
    scene.parameters['seed']=seed
    if not seed:return scene
    rng=random.Random(seed)
    if task in ('tower','cantilever'):
        for b in scene.bodies:
            if b.static:continue
            x,y,z=b.position
            b.position=(x+rng.uniform(-.006,.006),y+rng.uniform(-.008,.008),z)
            b.q=quat((0,0,1),math.radians(rng.uniform(-4,4)))
    elif task=='jenga':
        dx,dy=rng.uniform(-.022,.022),rng.uniform(-.014,.014)
        cx,cy=scene.parameters['center_xy_m']
        scene.parameters['center_xy_m']=[cx+dx,cy+dy]
        for b in scene.bodies:
            if b.role=='material':
                x,y,z=b.position;b.position=(x+dx,y+dy,z)
    elif task=='rods':
        for b in scene.bodies:
            if b.role=='rod' and rng.getrandbits(1):
                # A local half-turn reverses the handle while preserving the shaft and its holes.
                w,x,y,z=b.q
                b.q=(-x,w,z,-y)
    elif task=='rocker':
        cargo=[b for b in scene.bodies if b.name.startswith('cargo_')]
        slots=[b.position[:2] for b in cargo]
        rng.shuffle(slots)
        for b,(x,y) in zip(cargo,slots):b.position=(x,y,b.position[2])
    return scene
