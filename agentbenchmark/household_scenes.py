"""Everyday tabletop tasks. SI geometry; all mechanisms are declared in parameters."""
import math
import numpy as np
from .geometry import Body, Part, Scene, quat
from .scenes import table, box

NAMES = {'wipe': 'Table wiping', 'grocery': 'Grocery packing', 'sweep': 'Brush and dustpan'}


def container(name, size, position, *, height, thickness=.003, static=False,
              color=(.55, .65, .62), role='container', density=650., front=True):
    x, y = size; t = thickness
    parts = [Part('box', (x, y, t), (0, 0, t/2)),
             Part('box', (t, y, height), (-(x-t)/2, 0, height/2)),
             Part('box', (t, y, height), ((x-t)/2, 0, height/2)),
             Part('box', (x-2*t, t, height), (0, (y-t)/2, height/2))]
    if front: parts.append(Part('box', (x-2*t, t, height), (0, -(y-t)/2, height/2)))
    return Body(name, parts, position, static=static, density=density, role=role, color=color)


def mug(name, position):
    r, t, h = .030, .003, .065
    parts = [Part('cylinder', (r, t), (0, 0, t/2))]
    for a in np.arange(48)*2*math.pi/48:
        parts.append(Part('box', (2*r*math.tan(math.pi/48), t, h),
                          ((r-t/2)*math.cos(a), (r-t/2)*math.sin(a), h/2), quat((0,0,1), a+math.pi/2)))
    # Open rectangular loop, easy to pinch; no invisible filled handle collider.
    parts += [Part('box', (.024,.008,.008), (.039,0,.014)),
              Part('box', (.024,.008,.008), (.039,0,.052)),
              Part('box', (.008,.008,.046), (.047,0,.033))]
    return Body(name, parts, position, density=900, color=(.18,.46,.52), role='dinnerware')


def wipe(seed):
    rng = np.random.default_rng(seed)
    plate_xy = (-.13 + rng.uniform(-.018,.018), -.13)
    cup_xy = (.12 + rng.uniform(-.018,.018), -.08)
    bodies = [table(), container('staging_tray', (.25,.18), (0.,-.38,.001), height=.018,
                                static=True, color=(.70,.58,.39)),
              Body('plate', [Part('cylinder',(.066,.005), (0,0,.0025))] +
                   [Part('box',(.014,.006,.010), (.063*math.cos(a),.063*math.sin(a),.007), quat((0,0,1),a+math.pi/2))
                    for a in np.arange(32)*2*math.pi/32], (*plate_xy,.001), density=900,
                   role='dinnerware', color=(.86,.87,.80)),
              mug('mug',(*cup_xy,.001)),
              Body('spoon', [Part('box',(.016,.095,.004),(0,-.025,.003)),
                             Part('cylinder',(.015,.004),(0,.030,.003))], (-.015,-.20,.001),
                   density=550, role='dinnerware', color=(.65,.68,.69)),
              box('cloth',(.065,.048,.018),(-.30,-.32,.010),density=150,friction=.85,
                  color=(.22,.53,.58),role='tool')]
    # Individual surface texels represent a stain field, not removable rigid bodies.
    stains=[]
    stain_centers=[plate_xy, cup_xy, (-.13,-.24), (.11,-.23)]
    # These edge cells contain less than 5% opacity in the fixed coffee decal.
    # Exclude them so invisible texture padding cannot become hidden dirt targets.
    transparent_cells={(0,-5),(-3,-4),(4,-3),(-5,0),(-4,2),(4,2),(-4,3),
                       (-3,3),(4,3),(-3,4),(-2,4),(3,4),(0,5)}
    for center in stain_centers:
        for iy in range(-5,6):
            for ix in range(-5,6):
                if ix*ix+iy*iy<=25 and (ix,iy) not in transparent_cells:
                    stains.append([center[0]+ix*.0045,center[1]+iy*.0045])
    return Scene('wipe',NAMES['wipe'],bodies,{
        'seed':seed,'layout_version':'household-v1','items':['plate','mug','spoon'],
        'restore_poses':{b.name:[*b.position,*b.q] for b in bodies if b.role=='dinnerware'},
        'staging_inner_xy_m':[.244,.174],'stains_xy_m':stains,'stain_centers_xy_m':stain_centers,
        'stain_radius_m':.0028,'stain_cell_spacing_m':.0045,
        'wipe_distance_m':.035,'cloth_half_xy_m':[.0325,.024],
        'restore_position_tolerance_m':.018,'restore_angle_degrees':15.,
        'restore_yaw_free_items':['plate'],
        'physical_model':'folded microfiber cloth represented by a rigid pad; contact-gated surface stain removal, no fluid/cloth deformation',
        'threshold_status':'development; native contact calibration pending'})


def grocery(seed):
    rng=np.random.default_rng(seed)
    from .kraft_bag import build_sack
    paper,joints,dimensions=build_sack()
    # The egg carton needs an unobstructed lateral grip on both long faces.
    # The right supply position clears the loaded sack throughout the seed jitter.
    supply=[(-.22,-.12),(-.25,-.24),(-.18,-.38),(-.29,-.37),(.190,-.210)]
    supply=[(x+rng.uniform(-.008,.008),y+rng.uniform(-.008,.008)) for x,y in supply]
    bodies=[table(),*paper,
        box('milk',(.044,.044,.090),(*supply[0],.046),density=950,color=(.84,.87,.82),role='grocery'),
        Body('can',[Part('cylinder',(.024,.058))],(*supply[1],.030),density=1050,color=(.61,.22,.12),role='grocery'),
        box('pasta',(.067,.026,.090),(*supply[2],.046),density=350,color=(.86,.63,.20),role='grocery'),
        # A fruit has a resting base, unlike a freely rolling sphere.
        Body('apple',[Part('sphere',(.026,),(0,0,.004)),
                      Part('cylinder',(.016,.004),(0,0,-.023))],
             (*supply[3],.026),density=650,color=(.58,.12,.07),role='grocery'),
        box('eggs',(.112,.074,.037),(*supply[4],.0195),density=180,color=(.36,.28,.16),role='fragile')]
    return Scene('grocery',NAMES['grocery'],bodies,{
        'seed':seed,'layout_version':'gusseted-kraft-sack-v4','items':['milk','can','pasta','apple','eggs'],
        **dimensions,
        'paper_solver_iterations':[255,64],
        'physics_substeps_per_control_tick':4,
        'opening_protocol':'finger-crosses-closed-rim-threshold-v1',
        'lift_height_m':.070,'lift_hold_s':1.,'maximum_tilt_degrees':20.,
        'egg_crush_force_N':1.2,'egg_crush_duration_s':.12,'egg_impact_Ns':.12,
        'physical_model':'handle-free SOS kraft sack with a glued bottom and hinged, load-bearing paper facets. Side gussets, diagonal creases and rim deform under contact.',
        'threshold_status':'development damage thresholds, not calibrated real egg strength'},joints)


def sweep(seed):
    rng=np.random.default_rng(seed)
    pan=container('dustpan',(.135,.115),(.13,-.17,.001),height=.028,thickness=.002,
                  color=(.18,.43,.49),role='tool',front=False,density=450)
    pan.parts += [Part('box',(.135,.032,.001),(0,-.069,.0008),quat((1,0,0),.035)),
                  Part('box',(.024,.105,.016),(0,.101,.032))]
    brush=Body('brush',[Part('box',(.09,.030,.014),(0,0,.026)),
                         Part('box',(.022,.105,.016),(0,-.064,.036))]+
                        [Part('box',(.003,.003,.018),(x,y,.009))
                         for x in np.linspace(-.040,.040,15) for y in (-.010,-.003,.004,.011)],
               (-.32,-.23,.001),density=320,friction=.7,role='tool',color=(.65,.43,.22))
    # The handle rests on a separate block at pickup. An attached block under
    # its tail wedges between the table and pan and levers the bristles up.
    brush_rest=box('brush_rest',(.024,.018,.028),(-.32,-.335,.014),
                   static=True,role='fixture',color=(.43,.32,.22))
    bodies=[table(),pan,brush,brush_rest,
            container('bin',(.16,.14),(.35,-.20,.001),height=.115,thickness=.004,
                      static=True,color=(.31,.37,.35))]
    for i in range(12):
        x=-.14+(i%4)*.035+rng.uniform(-.004,.004);y=-.24+(i//4)*.032+rng.uniform(-.004,.004)
        if i%3==0:part=Part('box',(.009,.007,.006));z=.004
        elif i%3==1:part=Part('sphere',(.0045,));z=.0055
        else:part=Part('box',(.006,.012,.004));z=.003
        bodies.append(Body(f'crumb_{i:02d}',[part],(x,y,z),density=450,friction=.45,
                           role='debris',color=(.68+.02*(i%3),.46,.20)))
    return Scene('sweep',NAMES['sweep'],bodies,{
        'seed':seed,'layout_version':'sweep-separate-brush-rest-v2',
        'sweep_transport_protocol':'bristle-directed-chain-v1',
        'brush_bristle_colliders':[f'shape_{i}' for i in range(2,len(brush.parts))],
        'debris':[f'crumb_{i:02d}' for i in range(12)],
        'pan_inner_xy_m':[.131,.111],'bin_inner_xy_m':[.152,.132],
        'pan_floor_m':.002,'bin_floor_m':.004,'bin_rim_m':.115,
        'physical_model':'individual dynamic rigid crumbs; rigid brush filaments and beveled dustpan lip, no suction or scripted collection',
        'threshold_status':'development; native brush/lip contact calibration pending'})


def build(task,seed=0):
    if type(seed) is not int or seed<0:raise ValueError('Seed must be a nonnegative integer')
    return {'wipe':wipe,'grocery':grocery,'sweep':sweep}[task](seed)
