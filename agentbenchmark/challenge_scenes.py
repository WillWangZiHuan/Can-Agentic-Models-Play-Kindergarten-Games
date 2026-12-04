"""Table-relative geometry for the five open-ended manipulation tasks."""
import math
import random

from .geometry import Body, Part, Scene, quat
from .scenes import box, table

NAMES = {'pedestal': 'Platform foot replacement', 'rollers': 'Roller transport',
         'mirror': 'Mirror tracking', 'bins': 'Dual-tank water regulation', 'pendulums': 'Pendulum synchronization'}
REGULATION = {'mirror', 'bins', 'pendulums'}
BLUE = (.12, .46, .76)
GOLD = (.92, .55, .10)
GREEN = (.18, .63, .41)


def hinge(name, axis, anchor):
    return dict(name=name+'_joint', body=name, axis=axis, world_anchor=anchor, local_anchor=(0, 0, 0))


def pedestal(b, p, joints, rng):
    side=1 if not p['seed'] else rng.choice((-1,1))
    x,y=.092*side,-.240
    p.update(target_foot_xy_m=[x,y],slot_tolerance_m=.009,
             retained_feet=['rear_left','rear_right','other_front'])
    h=.104
    legs=[Part('box',(.031,.031,.003),(0,0,-h/2+.0015)),
          Part('box',(.030,.030,h-.006)),
          Part('box',(.031,.031,.003),(0,0,h/2-.0015))]
    for name,fx,fy in [('rear_left',-.092,-.160),('rear_right',.092,-.160),('other_front',-x,y),
                       ('old_0',x,y),('new_0',.095*side+(rng.uniform(-.007,.007) if p['seed'] else 0.),-.335)]:
        b.append(Body(name,list(legs),(fx,fy,h/2+.0001),density=1500,friction=.54,color=(.32,.36,.33)))
    b.append(box('platform',(.235,.115,.012),(0,-.20,h+.0063),color=(.73,.68,.55)))
    b.append(box('cargo_0',(.033,.033,.038),(0,-.20,h+.0316),density=7100,color=GREEN))


def rollers(b, p, joints, rng):
    sign = rng.choice((-1, 1))
    p.update(start_x=-sign*.20, goal_x=sign*.20, goal_y=-.24, goal_half_size=(.085,.095))
    for i, x in enumerate((-.248, -.200, -.152)):
        b.append(Body(f'roller_{i}', [Part('cylinder', (.015, .15))],
                      (sign*x, -.24, .0151), quat((1,0,0),math.pi/2),
                      color=((.55,.32,.15),(.60,.37,.19),(.53,.31,.16))[i],
                      density=2700,bore_radius=.0115,friction=.58))
    # Low indexing ribs at the outboard ends park the unloaded rollers on reset.
    # A push lifts a roller by less than 1 mm as it rolls off either side.
    ribs=[Part('box',(.002,.010,.0009),(sign*x+dx,dy,.00045))
          for x in (-.248,-.200,-.152) for dx in (-.0065,.0065) for dy in (-.067,.067)]
    b.append(Body('roller_dock',ribs,(0,-.24,0),static=True,color=(.18,.20,.19)))
    crate=[Part('box',(.14,.096,.0035),(0,0,z)) for z in (-.01875,.01875)]
    for sign2 in (-1,1):
        crate.append(Part('box',(.14,.0035,.034),(0,sign2*.04625,0)))
        crate.append(Part('box',(.0035,.089,.034),(sign2*.06825,0,0)))
    b.append(Body('crate',crate,(p['start_x'],-.24,.0507),color=BLUE,density=680,friction=.64))
    if p['seed']:
        dy=rng.uniform(-.012,.012)
        for body in b:
            if body.name!='table':
                x,y,z=body.position;body.position=(x,y+dy,z)
        p['goal_y']+=dy


def mirror(b, p, joints, rng):
    p.update(source=(0.,-.39,.26), direction=(0.,.8,-.6), screen_y=.10,
             screen_center_z=.21, screen_half_size=(.155,.145), target_radius=.024,
             phase=rng.random()*2*math.pi)
    b.append(box('screen', (.32,.008,.30), (0,.104,.21), static=True, color=(.65,.68,.70)))
    # All mounts are real fixtures, so the arm cannot pass through a support.
    b.append(Body('lamp', [Part('cylinder',(.018,.057),(0,0,0),quat((1,0,0),-math.atan2(.8,-.6))),
                  Part('cylinder',(.006,.268),(0,-.013,-.136)),Part('box',(.085,.074,.009),(0,-.013,-.272))],
                  (0,-.4128,.2771),static=True,color=GOLD))
    for i,x in enumerate((-.125,.125)):
        b.append(Body(f'screen_foot_{i}',[Part('box',(.030,.085,.009)),
                      Part('box',(.010,.014,.082),(0,0,.042))],(x,.108,.0045),static=True))
    # A passive optical rest supports the mirror at working height. The
    # transverse handle leaves both the incoming and outgoing rays clear.
    cradle=[Part('box',(.090,.095,.006),(0,0,.003))]
    for y in (-.034,.034):
        cradle.append(Part('box',(.013,.012,.042),(0,y,.027)))
        cradle.append(Part('box',(.065,.012,.006),(0,y,.051)))
    b.append(Body('mirror_rest',cradle,(0,-.120,0),static=True))
    b.append(Body('mirror', [Part('box',(.103,.081,.008)),
                            Part('box',(.022,.072,.014),(0,-.074,0))],
                  (0,-.120,.0582),quat((0,0,1),math.pi/2),color=(.74,.82,.86),role='tool'))


def pendulums(b, p, joints, rng):
    p.update(lengths=[.132,.145], follower_initial_speed=-rng.uniform(2.5,3.0),
             passive_damping_Nms_per_rad=.000025,kinematic=['pendulum_0'],
             reference_amplitude_rad=math.radians(rng.uniform(21.,27.)))
    for i, length in enumerate(p['lengths']):
        x = (-.105,.105)[i]
        anchor = (x,-.22,.235)
        b.append(box(f'frame_{i}',(.022,.024,.24),(x,-.158,.12),static=True))
        b.append(box(f'axle_{i}',(.016,.052,.016),(x,-.188,.235),static=True))
        # The weighted foot sits on the table around the upright.
        b.append(box(f'foot_{i}',(.057,.036,.012),(x,-.128,.0061),color=(.20,.23,.25)))
        b.append(box(f'dial_{i}',(.156,.004,.094),(x,-.161,.190),static=True))
        name='pendulum_'+str(i)
        b.append(Body(name,[Part('box',(.006,.009,length),(0,0,-length/2),density_override=7800),
                            Part('sphere',(.021,),(0,0,-length),density_override=8450)],anchor,color=(BLUE,GOLD)[i]))
        if i==1:joints.append(hinge(name,'Y',anchor))
    p['natural_angular_frequencies']=[]
    for body in b:
        if body.name.startswith('pendulum_'):
            mass,com,inertia=body.mass_properties()
            d=abs(com[2])
            p['natural_angular_frequencies'].append(math.sqrt(mass*9.81*d/(inertia[1,1]+mass*d*d)))


def bins(b, p, joints, rng):
    p.update(bin_x=[-.175,-.065],bin_y=-.132,bin_floor=.045,
             tank_width_m=.088,tank_depth_m=.064,tank_height_m=.115,
             initial_level_m=.059,level_band_m=[.049,.069],supply_m3_s=.000069,
             full_split_angle_rad=.24,drain_half_period_s=6.4 if not p['seed'] else rng.uniform(5.8,7.2),
             drain_phase_rad=0. if not p['seed'] else rng.uniform(-math.pi,math.pi),
             passive_damping_Nms_per_rad=.0015)
    w,d,h=p['tank_width_m'],p['tank_depth_m'],p['tank_height_m']
    y,z=p['bin_y'],p['bin_floor']
    for i,x in enumerate(p['bin_x']):
        walls=[Part('box',(w+.004,d+.004,.005),(0,0,-.0025)),
               Part('box',(w,.002,h),(0,-d/2-.001,h/2)),Part('box',(w,.002,h),(0,d/2+.001,h/2))]
        for sign in (-1,1):
            walls.append(Part('box',(.002,d+.004,h),(sign*(w/2+.001),0,h/2)))
        b.append(Body(f'tank_{i}',walls,(x,y,z),static=True,color=(.71,.84,.87)))
        dx=x-.35*w
        outlet=[Part('cylinder',(.0045,.021),(0,-.008,.005),quat((1,0,0),math.pi/2)),
                Part('cylinder',(.0045,.010),(0,-.017,.001))]
        b.append(Body(f'water_drain_{i}',outlet,(dx,y-d/2,z),static=True,color=(.48,.55,.53)))
    b.append(Body('water_base',[Part('box',(.235,.125,.009)),Part('box',(.216,.077,.010),(0,.009,.032)),
        Part('box',(.013,.066,.032),(-.087,.009,.014)),Part('box',(.013,.066,.032),(.087,.009,.014)),
        Part('box',(.216,.003,.013),(0,-.060,.007)),Part('box',(.003,.037,.013),(-.106,-.042,.007)),
        Part('box',(.003,.037,.013),(.106,-.042,.007))],
        (-.12,y-.009,.0045),static=True,color=(.15,.28,.28)))
    # Rear riser, valve manifold, and two open downward-facing nozzles.
    pipe=[Part('cylinder',(.007,.207),(0,0,.1035)),
          Part('cylinder',(.008,.085),(0,-.040,.206),quat((1,0,0),math.pi/2)),
          Part('cylinder',(.008,.088),(0,-.082,.206),quat((0,1,0),math.pi/2))]
    for x in (-.042,.042):
        pipe.append(Part('cylinder',(.007,.025),(x,-.082,.194)))
    b.append(Body('water_pipe',pipe,(-.12,y+.082,0.),static=True,color=(.50,.58,.56)))
    x,y,z=-.12,-.27,.115
    b.append(box('splitter',(.019,.019,.090),(x,y,z),color=BLUE))
    b.append(Body('splitter_stand',[Part('box',(.024,.018,.120)),
        Part('box',(.045,.055,.008),(0,-.008,-.056)),
        Part('cylinder',(.012,.009),(0,-.0125,.055),quat((1,0,0),math.pi/2))],
        (x,-.242,.060),static=True))
    joints.append(hinge('splitter','Y',(x,y,z)))


def build(task, seed=0):
    bodies, joints = [table()], []
    parameters = {'seed':seed}
    if task in REGULATION:
        parameters['horizon_s']=18.
    builders = {'pedestal':pedestal, 'rollers':rollers, 'mirror':mirror, 'bins':bins, 'pendulums':pendulums}
    builders[task](bodies,parameters,joints,random.Random(seed))
    return Scene(task,NAMES[task],bodies,parameters,joints)


RULES = {
    'pedestal':'A weight rests at the center of a platform with four identical feet. Replace the front foot nearest the spare with that spare, in the same position. Keep the other three feet in place and the platform and weight stable. Move the old foot away and withdraw both arms. The replacement must bear load throughout the final second.',
    'rollers':'Transport the strapped crate into the marked zone on three reusable rollers. Keep the crate supported by rollers in contact with the table throughout. Lifting the crate or dragging it along the table is prohibited. Move at least one rear roller to the front and put it under load again. Progress weights three components equally: distance advanced after release, full entry into the zone, and reuse of a load-bearing roller.',
    'mirror':'Hold the mirror by its handle and reflect light onto the moving green target. Time accrues while the mirror is held and the center of the spot reflected from its finite surface lies inside the target.',
    'bins':'Use the front lever to divide a fixed inflow between two draining tanks. Moving it toward a tank increases its share. Time accrues while both water surfaces are between their lower and upper marks.',
    'pendulums':'The mechanism drives the left pendulum at a fixed rhythm. Leave it untouched. Push only the right pendulum and release it to follow the reference. Time accrues after release when the pendulums move in the same direction, differ in phase by at most 22 degrees and differ in amplitude by at most 5 degrees.'
}
