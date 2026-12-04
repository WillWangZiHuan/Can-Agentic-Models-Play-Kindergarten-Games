"""Six dynamic tabletop apparatuses; SI geometry, no privileged policy inputs.

Parameters are development defaults until native acceptance. Motors describe
external machinery, never a robot manipulation policy.
"""
import math
import numpy as np
from .geometry import Body, Part, Scene, quat
from .scenes import box, table

NAMES = {'catch': 'Selective catching', 'train': 'Moving train transfer', 'goalkeeper': 'Tabletop goalkeeping',
         'curling': 'Tabletop curling', 'carry': 'Spoon transport', 'push': 'Slider tracking'}
TEAL = (.04, .40, .40)
ORANGE = (.94, .34, .08)
IVORY = (.86, .84, .75)
DARK = (.055, .075, .09)
GREEN = (.08, .62, .20)
RED = (.80, .035, .045)


def ring_parts(radius, thickness, height, z, segments=48):
    """Open annular wall made from tangent convex panels (never a solid cup)."""
    width = 2*(radius+thickness/2)*math.tan(math.pi/segments)
    return [Part('box', (width, thickness, height),
                 (radius*math.cos(a), radius*math.sin(a), z), quat((0,0,1), a+math.pi/2))
            for a in np.arange(segments)*2*math.pi/segments]


def cup(name, position, radius=.045, depth=.07, color=TEAL):
    parts = [Part('cylinder', (radius+.003, .006), (0,0,.003))]
    parts += ring_parts(radius+.0015, .003, depth, .006+depth/2)
    # Exposed rectangular grip: no hidden grasp constraint or fixed attachment.
    parts += [Part('box', (.025,.095,.014), (0,-radius-.043,.028)),
              Part('box', (.025,.012,.028), (0,-radius-.002,.014))]
    return Body(name, parts, position, density=700, role='tool', color=color, friction=.7)


def tray(name, position, size=(.12,.10), *, static=False, color=TEAL, role='fixture'):
    x,y=size; h=.024; t=.004
    parts = [Part('box',(x,y,.006),(0,0,.003)),
             Part('box',(x,t,h),(0,-y/2+t/2,.006+h/2)),
             Part('box',(x,t,h),(0,y/2-t/2,.006+h/2)),
             Part('box',(t,y-2*t,h),(-x/2+t/2,0,.006+h/2)),
             Part('box',(t,y-2*t,h),(x/2-t/2,0,.006+h/2))]
    return Body(name,parts,position,static=static,color=color,role=role,density=700)


def pusher(name, position, *, paddle=False):
    head = (.08,.016,.048) if paddle else (.055,.016,.024)
    return Body(name,[Part('box',head,(0,0,head[2]/2)),
                Part('box',(.025,.095,.016),(0,-.0475,head[2]+.008))],
                position,role='tool',density=750,color=TEAL)


def tool_rest(tool):
    # Support the rear of the long handle, leaving its middle free for jaws.
    h=tool.parts[0].size[2]
    return box(tool.name+'_rest',(.032,.018,h),
               (tool.position[0],tool.position[1]-.084,h/2),static=True,
               color=IVORY,role='fixture')


def sphere(name, position, color=ORANGE, radius=.014):
    return Body(name,[Part('sphere',(radius,))],position,density=900,role='projectile',
                color=color,friction=.25)


def stadium(distance, half_straight=.18, radius=.16, center_y=-.11):
    """Arc-length parametrization: continuous tangent and constant motor speed."""
    straight=2*half_straight; arc=math.pi*radius
    s=distance%(2*straight+2*arc)
    if s < straight:
        return (-half_straight+s,center_y-radius,0.)
    if s < straight+arc:
        a=-math.pi/2+(s-straight)/radius
        return (half_straight+radius*math.cos(a),center_y+radius*math.sin(a),a+math.pi/2)
    if s < 2*straight+arc:
        return (half_straight-(s-straight-arc),center_y+radius,math.pi)
    a=math.pi/2+(s-2*straight-arc)/radius
    return (-half_straight+radius*math.cos(a),center_y+radius*math.sin(a),a+math.pi/2)


def catch(seed=0):
    rng=np.random.default_rng(seed)
    colors=np.array([0,0,0,0,1,1,1]);rng.shuffle(colors)
    angle=math.radians(11);length=.46;cy=.08;cz=.20
    slope_q=quat((1,0,0),angle)
    def world(x,y,z):
        return (x,cy+math.cos(angle)*y-math.sin(angle)*z,
                cz+math.sin(angle)*y+math.cos(angle)*z)
    # Open-top chute: the ball colors are never viewed through a lid.
    bodies=[table(),box('slide_clear',(.075,length,.006),(0,cy,cz),q=slope_q,
        static=True,role='glass',color=(.8,.92,.94),friction=.16)]
    for side in (-1,1):
        bodies.append(box(f'slide_wall_{"l" if side<0 else "r"}',(.004,length,.026),
            world(side*.039,0,.016),q=slope_q,static=True,role='glass',color=(.8,.92,.94)))
        # Two slim under-chute rails carry the sliding-bar bearings.
        bodies.append(box(f'slide_underrail_{side+1}',(.008,length,.069),
            world(side*.034,0,-.0385),q=slope_q,static=True,role='fixture',color=IVORY))
    for i,y in enumerate((-.037,.198)):
        rail_bottom=cz+math.tan(angle)*(y-cy)-.073/math.cos(angle)
        leg_height=rail_bottom-.016
        bodies.append(box(f'slide_crossbeam_{i}',(.15,.016,.016),
            (0,y,rail_bottom-.008),static=True,color=DARK,role='fixture'))
        for side in (-1,1):
            bodies.append(box(f'slide_leg_{i}_{side+1}',(.018,.022,leg_height),
                (side*.063,y,leg_height/2),static=True,color=DARK,role='fixture'))
            bodies.append(box(f'slide_foot_{i}_{side+1}',(.036,.05,.006),
                (side*.063,y,.003),static=True,color=DARK,role='fixture'))
    balls=[];gates=[];slots=[]
    for i,green in enumerate(colors):
        y=-.055+i*.047;z=cz+math.tan(angle)*(y-cy)+.020
        name=f'ball_{i:02d}';balls.append(name)
        bodies.append(sphere(name,(0,y,z),GREEN if green==0 else RED))
        gate=f'gate_{i:02d}';gates.append(gate)
        local_y=(y-.019-cy)/math.cos(angle);slots.append(local_y)
        # A 4 mm stop bar blocks the ball without hiding its upper hemisphere.
        # Its two stems remain inside their bearings during the whole stroke.
        parts=[Part('box',(.058,.004,.004),(0,0,.014))]
        parts += [Part('box',(.002,.002,.066),(side*.027,0,-.021)) for side in (-1,1)]
        bodies.append(Body(gate,parts,world(0,local_y,0),q=slope_q,
            role='actuator',color=(.55,.58,.60),density=2000))
        guides=[]
        for side in (-1,1):
            x=side*.027
            guides += [Part('box',(.0015,.006,.044),(x+dx,0,-.046)) for dx in (-.00225,.00225)]
            guides += [Part('box',(.003,.0015,.044),(x,dy,-.046)) for dy in (-.00225,.00225)]
        bodies.append(Body(f'slide_bearing_{i:02d}',guides,world(0,local_y,0),q=slope_q,
            static=True,role='fixture',color=IVORY))
    # Real floor slots admit the bars; the 28 mm balls bridge each 8 mm slot.
    floor=bodies[1]
    parts=[Part('box',(.0065,length,.006),(side*.03425,0,0)) for side in (-1,1)]
    start=-length/2
    for y in slots:
        parts.append(Part('box',(.062,y-.004-start,.006),(0,(start+y-.004)/2,0)))
        start=y+.004
    parts.append(Part('box',(.062,length/2-start,.006),(0,(start+length/2)/2,0)))
    floor.parts=parts
    bodies.append(cup('cup',(-.23,-.25,.001)))
    bodies.append(tray('reject_bin',(0,-.24,.002),(.19,.18),static=True,color=IVORY))
    return Scene('catch',NAMES['catch'],bodies,{
        'version':'dynamic-dev-v2','seed':seed,'kinematic':gates,
        'balls':balls,'green':[balls[i] for i,c in enumerate(colors) if c==0],
        'release_interval_s':8.,'ball_count':7,'slide_angle_deg':11.,'ball_radius_m':.014,
        'gate_retraction_m':.032,
        'cup_inner_radius_m':.045,'cup_floor_m':.006,'cup_rim_m':.076,
        'arming_tool':'cup','start_rule':'public start after cup is held',
        'transparent':['slide_clear','slide_wall_l','slide_wall_r'],
        'physics_materials':{'slide_clear':{'friction':.16},'reject_bin':{'restitution':.05}}})


def train(seed=0):
    bodies=[table()];kinematic=[]
    half=.18;rad=.16;perimeter=4*half+2*math.pi*rad
    chassis_z=.043  # 17 mm wheels touch the 16 mm rail tops.
    # Ties and rails have physical thickness, all below the moving wagon floors.
    for i in range(64):
        x,y,a=stadium(perimeter*i/64)
        bodies.append(box(f'tie_{i:02d}',(.017,.09,.007),(x,y,.0035),q=quat((0,0,1),a),
                          static=True,role='fixture',color=(.32,.22,.14)))
    for side in (-1,1):
        parts=[]
        for i in range(128):
            x,y,a=stadium(perimeter*i/128)
            parts.append(Part('box',(perimeter/128*1.02,.003,.009),
                (x-side*.029*math.sin(a),y+side*.029*math.cos(a),.0115),quat((0,0,1),a)))
        bodies.append(Body(f'rail_{side+1}',parts,(0,0,0),static=True,color=(.45,.48,.49),role='metal'))
    phase=float(np.random.default_rng(seed).uniform(0.,.16)) if seed else 0.
    offsets={'locomotive':phase+.46,'wagon_load':phase+.26,'wagon_unload':phase}
    for name,distance in offsets.items():
        x,y,a=stadium(distance)
        if name=='locomotive':
            parts=[Part('box',(.105,.078,.018),(0,0,.009)),
                   Part('cylinder',(.026,.065),(.016,0,.043),quat((0,1,0),math.pi/2)),
                   Part('box',(.037,.071,.051),(-.034,0,.042)),
                   Part('cylinder',(.011,.020),(.032,0,.067))]
            b=Body(name,parts,(x,y,chassis_z),role='actuator',color=ORANGE)
        else:
            b=tray(name,(x,y,chassis_z),(.22,.10),color=TEAL if name=='wagon_load' else ORANGE,role='actuator')
        b.q=quat((0,0,1),a);bodies.append(b);kinematic.append(name)
    cargo_specs = [
        ('box',[Part('box',(.034,.034,.032))],.016),
        ('cylinder',[Part('cylinder',(.018,.040))],.020),
        ('low_cross',[Part('box',(.044,.018,.016)),
                      Part('box',(.018,.044,.016))],.008),
    ]
    cargo_groups = {'load':[], 'unload':[]}
    for group in cargo_groups:
        for i,(shape,parts,half_height) in enumerate(cargo_specs):
            name=f'{group}_cargo_{i:02d}';cargo_groups[group].append(name)
            if group=='unload':
                x,y,a=stadium(phase)
                position=(x+(i-1)*.064,y,chassis_z+.006+half_height+.001)
            else:
                position=(-.16+i*.065,-.44 if i in (1,2) else -.36,half_height+.001)
            bodies.append(Body(name,parts,position,color=[GREEN,TEAL,ORANGE][i],
                               role='cargo',density=700,friction=.6))
    bodies.append(tray('unload_station',(.12,-.36,.001),(.22,.08),static=True,color=IVORY))
    return Scene('train',NAMES['train'],bodies,{
        'version':'dynamic-dev-v2','seed':seed,'kinematic':kinematic,
        'speed_m_s':.035,'half_straight_m':half,'radius_m':rad,'center_y_m':-.11,
        'contact_stop':True,
        'motor_offsets_m':offsets,'tray_inner_xy_m':[.212,.092],
        'load_cargo':cargo_groups['load'],'unload_cargo':cargo_groups['unload'],
        'unload_station_inner_xy_m':[.212,.072],
        'cargo_shapes':['box','cylinder','low_cross'],
        'tray_floor_m':.006,'budget':100,'missed_pass_allowed':True})


# Frozen launch positions from native unopposed trials. Replaying an official
# shot does not depend on the version of NumPy used for candidate generation.
SHOT_BANK=(
    (0,0.046566973689294466),
    (1,0.004019352398087289),
    (18,-0.03423603846602527),
    (15,0.0655327451081518),
    (4,0.15063907589460498),
    (7,0.042532458645586774),
    (24,-0.057708595532432766),
    (25,-0.11535478070111735),
    (10,0.15504058127385165),
    (17,0.11732542955128653),
    (6,0.012975879500460696),
    (19,-0.027071209452051326),
    (28,0.11962353823393365),
    (3,-0.1408792831711677),
    (30,-0.08982840636373886),
    (29,-0.15298403007961658),
    (12,-0.08471968424312833),
    (27,0.06723031360210702),
    (32,-0.11551743767257887),
    (5,0.10370099407342928),
)
QUALIFIED_SHOTS=tuple(case_id for case_id,_ in SHOT_BANK)


def goalkeeper(seed=0):
    case_id,start_x=SHOT_BANK[seed%len(SHOT_BANK)]
    return _goalkeeper_layout(seed,case_id,start_x)


def goalkeeper_candidate(seed,case_id):
    start_x=float(np.random.default_rng(case_id).uniform(-.17,.17))
    return _goalkeeper_layout(seed,case_id,start_x)


def _goalkeeper_layout(seed,case_id,start_x):
    bodies=[table(),box('pitch',(.74,.61,.008),(0,-.035,.004),static=True,
                       role='surface',color=(.09,.32,.27),friction=.18)]
    for side in (-1,1):
        bodies.append(box(f'board_{side+1}',(.014,.61,.045),(side*.377,-.035,.0305),
                          static=True,role='fixture',color=IVORY))
        bodies.append(box(f'goalpost_{side+1}',(.016,.026,.10),(side*.12,-.332,.058),
                          static=True,role='fixture',color=IVORY))
    # Open the overhead approach to the tabletop goal. The top rail is attached
    # to the back of the rigid net; the front posts still define the goal line.
    bodies.append(box('crossbar',(.256,.026,.016),(0,-.472,.116),static=True,color=IVORY))
    catcher=tray('goal_catcher',(0,-.404,.001),(.26,.144),static=True,color=DARK)
    # The goal mouth is open at +Y. The rear and side rails retain a scored ball.
    del catcher.parts[2]
    bodies.append(catcher)
    # A rigid toy net: the visible strings are the actual collision geometry.
    net=[]
    for x in np.linspace(-.12,.12,13):
        net.append(Part('cylinder',(.0008,.11),(float(x),-.057,.061)))
    for z in np.linspace(.026,.116,6):
        net.append(Part('cylinder',(.0008,.24),(0,-.057,float(z)),quat((0,1,0),math.pi/2)))
        for side in (-1,1):
            net.append(Part('cylinder',(.0008,.13),(side*.12,.008,float(z)),quat((1,0,0),math.pi/2)))
    for side in (-1,1):
        for y in np.linspace(-.037,.063,6):
            net.append(Part('cylinder',(.0008,.11),(side*.12,float(y),.061)))
    bodies.append(Body('goal_net',net,(0,-.415,0),static=True,color=IVORY,role='fixture'))
    # Park outside the left touchline, with the grip inside the X5 front workspace.
    bodies.append(pusher('paddle',(-.48,-.34,.001),paddle=True))
    bodies.append(tool_rest(bodies[-1]))
    bodies.append(sphere('ball_00',(start_x,.21,.0225),IVORY))
    goal_offset=(0.,-.085,.085)[(case_id//2)%3]
    target_x=goal_offset if case_id%2==0 else (1 if case_id%4==1 else -1)*1.20-goal_offset/.45
    direction=np.array([target_x-start_x,-.51]);direction/=np.linalg.norm(direction)
    yaw=math.atan2(float(direction[0]),float(-direction[1]))
    hip=(start_x-.045*float(direction[0]),.21-.045*float(direction[1]),.121)
    # The swinging shin and boot are the actual kinematic contact body.
    # Its origin is the hip, so rotation produces a physical kicking arc.
    yaw_q=quat((0,0,1),yaw)
    from .dynamic_motion import kicking_quaternion
    bodies.append(Body('launcher',[
        Part('cylinder',(.009,.070),(0,0,-.047)),
        Part('box',(.030,.046,.022),(0,-.010,-.095))],
        hip,q=kicking_quaternion(yaw,.48),role='actuator',color=TEAL))
    figure=[Part('box',(.055,.032,.060),(-.014,0,.030)),
            Part('sphere',(.022,),(-.014,0,.084)),
            Part('cylinder',(.010,.100),(-.038,0,-.050)),
            Part('box',(.028,.048,.016),(-.038,-.012,-.105)),
            Part('cylinder',(.007,.055),(-.049,0,.026),quat((0,1,0),-.25)),
            Part('cylinder',(.007,.055),(.022,0,.026),quat((0,1,0),.25))]
    bodies.append(Body('launcher_player',figure,hip,q=yaw_q,static=True,role='fixture',color=(.61,.0123,.024)))
    return Scene('goalkeeper',NAMES['goalkeeper'],bodies,{
        'version':'dynamic-dev-v2','seed':seed,'kinematic':['launcher'],
        'frame_contact_limit_s':.30,'arming_tool':'paddle','ball_radius_m':.014,'goal_y_m':-.332,'goal_halfwidth_m':.112,
        'launch_x_m':start_x,'launch_direction_xy':direction.tolist(),'launch_yaw_rad':yaw,
        'shot_case_id':case_id,'pitch_height_m':.008,'crossbar_underside_m':.108,
        'kick_start_rad':.48,'kick_end_rad':-.62,
        'player_kit':{'club':'Manchester United','era':'2007-08','name':'RONALDO','number':7},
        'bounce_threshold_m_s':.05,'launch_duration_s':.22,'shot_kind':'direct' if case_id%2==0 else 'bank',
        # Inelastic launch contact; wall/paddle restitution remains independent
        # through the exported max combine mode.
        'physics_materials':{'pitch':{'friction':.18},'ball_00':{'friction':.18,'restitution':0.},
                            'board_0':{'friction':.05,'restitution':.72},'board_2':{'friction':.05,'restitution':.72},
                            'paddle':{'restitution':.60}}})


def curling(seed=0, *, mode=None):
    from .curling_rules import stroke_mode
    mode=stroke_mode(mode)
    rng=np.random.default_rng(seed);mu=float(rng.choice([.003,.004,.005]))
    bodies=[table(),box('rink',(.80,.68,.008),(0,-.02,.004),static=True,
                      role='surface',color=(.82,.87,.86),friction=mu)]
    for side in (-1,1):
        bodies.append(box(f'rail_{side+1}',(.014,.68,.03),(side*.407,-.02,.023),
                          static=True,color=TEAL,role='fixture'))
    if mode != 'hand_only':
        bodies.append(pusher('pusher',(-.14,-.37,.001)))
        bodies.append(tool_rest(bodies[-1]))
    for i in range(3):
        bodies.append(Body(f'puck_{i:02d}',[Part('cylinder',(.027,.018))],
            ((i-1)*.13+(float(rng.uniform(-.016,.016)) if seed else 0.),
             -.24+(float(rng.uniform(-.009,.009)) if seed else 0.),.018),density=1200,role='puck',color=[TEAL,ORANGE,(.5,.23,.7)][i],friction=mu))
    return Scene('curling',NAMES['curling'],bodies,{
        'stroke_mode':mode, 'version':'curling-hand-v4' if mode=='hand_only' else 'curling-strokes-v3',
        'seed':seed,'kinematic':[],
        'target_center_xy_m':[0.,.21],'target_radii_m':[.031,.068,.105],'release_line_y_m':-.13,
        'pucks':['puck_00','puck_01','puck_02'],'friction':mu,'bounce_threshold_m_s':.05,
        'trial_policy':'three physical pucks; released pucks remain; each puck is pushed once',
        # An absorbing push face sustains one stroke; side rails provide bounce.
        'physics_materials':{**{n:{'friction':mu,'restitution':0.} for n in ['rink','puck_00','puck_01','puck_02']},
                             **{n:{'friction':.1,'restitution':.8} for n in ['rail_0','rail_2']}}})


def carry(seed=0):
    bodies=[table()]
    spoon=cup('spoon',(-.29,-.28,.021),radius=.039,depth=.009,color=TEAL)
    # A shallow dish with low lip, not a deep container that trivially traps the ball.
    bodies.append(spoon)
    bodies.append(sphere('ball_00',(-.29,-.28,.021+.006+.012+.001),ORANGE,radius=.012))
    bodies.append(box('spoon_rest',(.06,.09,.02),(-.29,-.295,.01),static=True,color=IVORY))
    bodies.append(box('finish',(.13,.13,.006),(.14,-.28,.003),static=True,color=IVORY,role='goal'))
    # Staggered obstacles create a bend while leaving room for the cup and arm.
    bodies.append(box('obstacle_l',(.045,.24,.13),(-.14,-.34,.065),static=True,color=ORANGE))
    bodies.append(box('obstacle_r',(.045,.22,.13),(.04,-.07,.065),static=True,color=ORANGE))
    finish=[.14,-.28]
    if seed:
        rng=np.random.default_rng(seed)
        dx,dy=rng.uniform(-.012,.012),rng.uniform(-.020,.020)
        for b in bodies:
            if b.name in ('spoon','spoon_rest','ball_00'):
                x,y,z=b.position;b.position=(x+dx,y+dy,z)
        finish=[float(.14+rng.uniform(-.023,.023)),float(-.28+rng.uniform(-.024,.024))]
        goal=next(b for b in bodies if b.name=='finish')
        goal.position=(*finish,goal.position[2])
    return Scene('carry',NAMES['carry'],bodies,{
        'version':'dynamic-dev-v2','seed':seed,'kinematic':[],
        'spoon_inner_radius_m':.039,'spoon_floor_m':.006,'spoon_rim_m':.015,
        'ball_radius_m':.012,'finish_center_xy_m':finish,
        'finish_inner_xy_m':[.122,.122],'max_ball_height_m':.13,'goal_hold_s':.5,
        'physics_materials':{'ball_00':{'friction':.20,'restitution':.05},'spoon':{'friction':.20}}})


def push(seed=0):
    bodies=[table(),box('mat',(.72,.58,.006),(0,-.08,.003),static=True,
                       role='surface',color=(.62,.68,.65),friction=.35),
            box('slider',(.052,.042,.022),(.32,-.20,.018),color=ORANGE,role='slider',friction=.35),
            pusher('pusher',(-.14,-.37,.001))]
    bodies.append(tool_rest(bodies[-1]))
    return Scene('push',NAMES['push'],bodies,{
        'version':'dynamic-dev-v2','seed':seed,'kinematic':[],
        'target_center_xy_m':[.12,-.20],'target_amplitude_m':.14,'target_period_s':16.,
        'target_size_xy_m':[.13,.105],'scoring':'continuous_inside_seconds','target_phase_rad':float(np.random.default_rng(seed).uniform(0,2*math.pi)),
        'target_collision':False,'physics_materials':{'mat':{'friction':.35},'slider':{'friction':.35}}})


BUILDERS={'catch':catch,'train':train,'goalkeeper':goalkeeper,'curling':curling,'carry':carry,'push':push}


def build(task,seed=0):
    if type(seed) is not int or seed < 0:
        raise ValueError('Seed must be a nonnegative integer')
    scene=BUILDERS[task](seed)
    names=[b.name for b in scene.bodies]
    if len(names)!=len(set(names)):
        raise ValueError('Duplicate body identity')
    return scene
