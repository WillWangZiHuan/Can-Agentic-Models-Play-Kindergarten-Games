"""Manufactured miniature apparatus: continuous housings, real joints and tooling."""
import bpy
import numpy as np
import math
from mathutils import Quaternion
from build_products import material,mesh,lathe,tube,box,surface,ring_path

def apply_boolean(target,cutter,operation='DIFFERENCE'):
    bpy.context.view_layer.objects.active=target
    mod=target.modifiers.new('Machined opening','BOOLEAN');mod.operation=operation;mod.object=cutter;mod.solver='EXACT'
    bpy.ops.object.modifier_apply(modifier=mod.name);bpy.data.objects.remove(cutter,do_unlink=True)

def axial(obj,axis,location):
    obj.rotation_euler=(0,math.pi/2,0) if axis=='X' else (math.pi/2,0,0);obj.location=location;return obj

def wheel(x,y,mat,metal):
    o=lathe('turned_wheel_rim',[(.010,-.004),(.015,-.004),(.017,-.003),(.017,.002),(.018,.003),(.018,.004),(.015,.004),(.013,.002),(.010,.002),(.010,-.004)],mat,96);axial(o,'Y',(x,y,-.013))
    for a in np.linspace(0,math.tau,9)[:-1]:
        tube('cast_wheel_spoke',[(x+r*math.cos(a),y,-.013+r*math.sin(a)) for r in [.003,.013]],.0013,mat,4)
    o=lathe('wheel_hub',[(0,-.004),(.0045,-.004),(.005,-.003),(.005,.004),(.003,.005),(0,.005)],metal,64);axial(o,'Y',(x,y,-.013))

def locomotive():
    enamel=material('engine_burgundy',(.25,.012,.018),.32,.24)
    dark=material('engine_black',(.017,.022,.022),.39,.25)
    metal=material('nickel_hardware',(.45,.49,.50),.25,.85)
    brass=material('lamp_brass',(.52,.30,.065),.27,.85)
    glass=material('cab_blue_glass',(.025,.075,.086),.12,.35)
    ivory=material('lamp_lens',(.67,.65,.46),.23)
    box('cast_chassis',(0,0,.009),(.105,.078,.018),dark,.002)
    boiler=lathe('rolled_boiler',[(0,-.0325),(.021,-.0325),(.025,-.031),(.026,-.027),(.026,.027),(.025,.031),(.022,.0325),(0,.0325)],enamel,128);axial(boiler,'X',(.016,0,.043))
    for x in [-.005,.021,.043]:
        o=lathe('boiler_band',[(.0257,-.0007),(.0263,-.0007),(.0263,.0007),(.0257,.0007)],brass,96);axial(o,'X',(x,0,.043))
    cab=box('cab_cast_shell',(-.034,0,.042),(.037,.071,.051),enamel,.0016)
    for mod in list(cab.modifiers):
        bpy.context.view_layer.objects.active=cab;bpy.ops.object.modifier_apply(modifier=mod.name)
    cutter=box('cab_inner',(-.034,0,.041),(.032,.066,.043),dark,.001)
    apply_boolean(cab,cutter)
    for side in [-1,1]:
        cutter=box('window_cut',(-.034,side*.035,.051),(.022,.010,.017),dark,.003)
        for mod in list(cutter.modifiers):
            bpy.context.view_layer.objects.active=cutter;bpy.ops.object.modifier_apply(modifier=mod.name)
        apply_boolean(cab,cutter)
        box('window_pane',(-.034,side*.0345,.051),(.021,.0006,.016),glass,.001)
        tube('cab_door_pull',[(-.021,side*.036,.032),(-.021,side*.036,.037)],.0007,metal,4)
        box('cab_step',(-.034,side*.042,.011),(.025,.009,.003),metal,.0006)
        for x in np.linspace(-.048,-.020,6):tube('cab_step_tread',[(x,side*.039,.0127),(x,side*.045,.0127)],.00025,dark,2)
    modifier=cab.modifiers.new('Window edge finish','BEVEL');modifier.width=.00035;modifier.segments=3
    modifier=cab.modifiers.new('Cab wall normals','WEIGHTED_NORMAL');modifier.keep_sharp=True
    surface('rolled_cab_roof',33,17,lambda u,v:(-.056+.044*v,(u-.5)*.083,.068+.006*math.sin(math.pi*u)),dark,2,.0025,reverse=True)
    stack=lathe('hollow_chimney',[(.009,.058),(.010,.060),(.010,.071),(.012,.075),(.012,.078),(.009,.078),(.0075,.074),(.0075,.062)],dark,96);stack.location.x=.032
    for x in [-.034,.034]:
        for side in [-1,1]:wheel(x,side*.029,dark,metal)
    for side in [-1,1]:
        tube('drive_connecting_rod',[(-.034,side*.035,-.012),(.034,side*.035,-.012)],.0018,metal,4)
        tube('boiler_steam_pipe',[(-.015,side*.027,.038),(.025,side*.027,.038),(.039,side*.023,.030)],.0012,brass,4)
    lamp=lathe('headlamp_housing',[(0,-.003),(.010,-.003),(.011,-.002),(.011,.002),(.0085,.003),(0,.003)],brass,96);axial(lamp,'X',(.052,0,.047))
    lens=lathe('headlamp_lens',[(0,0),(.008,0),(.0085,.0003),(.007,.001),(0,.0015)],ivory,96);axial(lens,'X',(.055,0,.047))
    for end in [-1,1]:
        tube('drawbar',[(end*.050,0,.007),(end*.069,0,.007)],.0025,metal,4)
        tube('coupling_loop',[(end*.070+.004*math.cos(a),.005*math.sin(a),.007) for a in np.linspace(0,math.tau,40)],.0011,metal,3)
    # Small flush rivets around the smokebox lid and cab frame.
    for a in np.linspace(0,math.tau,13)[:-1]:
        o=lathe('boiler_rivet',[(0,0),(.0008,0),(.0008,.0006),(0,.0009)],metal,24);axial(o,'X',(.049,.020*math.cos(a),.043+.020*math.sin(a)))

def wagon():
    enamel=material('wagon_cream_enamel',(.47,.39,.23),.4,.2)
    metal=material('wagon_hardware',(.34,.37,.37),.3,.8)
    dark=material('wagon_undercarriage',(.025,.029,.028),.48,.3)
    # Continuous stamped tray: rounded corners, return lip, corrugated floor.
    profiles=[(.001,.216,.096,.004),(.003,.220,.100,.004),(.027,.220,.100,.004),(.030,.220,.100,.004),(.031,.217,.097,.004),(.030,.212,.092,.004),(.027,.212,.092,.004),(.007,.212,.092,.004),(.006,.208,.088,.004)]
    from build_products import rounded_xy
    points=[];fs=[];uv=[];n=128
    for j,(z,w,d,r) in enumerate(profiles):
        for i,a in enumerate(np.linspace(0,math.tau,n,endpoint=False)):points.append((*rounded_xy(a,w,d,r),z));uv.append((i/n,j/len(profiles)))
    for j in range(len(profiles)-1):
        for i in range(n):k=j*n+i;q=j*n+(i+1)%n;fs.append((k,q,q+n,k+n))
    fs.extend([tuple(reversed(range(n))),tuple((len(profiles)-1)*n+i for i in range(n))]);mesh('stamped_wagon_tray',points,fs,enamel,uv,1)
    for x in np.linspace(-.095,.095,12):tube('floor_pressing',[(x,-.040,.0064),(x,.040,.0064)],.00045,enamel,3)
    for side in [-1,1]:
        for x in np.linspace(-.095,.095,7):box('side_stiffener',(x,side*.0502,.017),(.0025,.001,.022),enamel,.0007)
    box('underslung_chassis',(0,0,-.002),(.193,.045,.010),dark,.001)
    for x in [-.075,.075]:
        for side in [-1,1]:wheel(x,side*.029,dark,metal)
    for end in [-1,1]:
        tube('drawbar',[(end*.103,0,.007),(end*.123,0,.007)],.0025,metal,4)
        tube('coupling_loop',[(end*.124+.004*math.cos(a),.005*math.sin(a),.007) for a in np.linspace(0,math.tau,40)],.0011,metal,3)

def handled_bowl(deep):
    r=.048 if deep else .042;h=.076 if deep else .015
    body=material('measuring_cup_blue' if deep else 'scoop_stainless',(.025,.19,.29) if deep else (.45,.49,.52),.32 if deep else .25,0 if deep else .88)
    grip=material('tool_soft_grip',(.028,.038,.039),.76)
    profile=[(0,.001),(r-.004,.001),(r-.001,.002),(r,.005),(r,.007)]
    profile.extend((r,float(z)) for z in np.linspace(.009,h-.002,12))
    profile.extend([(r-.0005,h),(r-.0015,h+.0003),(r-.0025,h),(r-.003,h-.0015)])
    profile.extend((r-.003,float(z)) for z in np.linspace(h-.002,.008,12))
    profile.extend([(r-.003,.0075),(r-.0038,.0065),(r-.005,.006),(r-.007,.006),(0,.006)])
    lathe('formed_bowl',profile,body,128)
    # Grip is one rounded, slightly waisted form with a tapered neck.
    end=-r-.087
    profiles=[(-r+.001,.010,.014,.014),(-r-.007,.012,.008,.026),(-r-.014,.0125,.007,.028),(-r-.040,.0118,.007,.028),(-r-.075,.0125,.007,.028),(end,.010,.005,.028),(end-.002,.004,.002,.028)]
    points=[];fs=[];uv=[];n=48
    for j,(y,rx,rz,z) in enumerate(profiles):
        for i in range(n):a=i/n*math.tau;points.append((rx*math.cos(a),y,z+rz*math.sin(a)));uv.append((i/n,j/len(profiles)))
    for j in range(len(profiles)-1):
        for i in range(n):k=j*n+i;q=j*n+(i+1)%n;fs.append((k,q,q+n,k+n))
    fs.extend([tuple(reversed(range(n))),tuple((len(profiles)-1)*n+i for i in range(n))]);mesh('continuous_ergonomic_handle',points,fs,body,uv,2)
    for y in np.linspace(-r-.025,-r-.074,10):tube('grip_cross_rib',[(-.009,y,.0338),(0,y-.0005,.0352),(.009,y,.0338)],.00055,grip,4)
    if deep:
        ink=material('cup_measurement_marks',(.70,.77,.75),.7)
        for j,z in enumerate(np.linspace(.018,.065,6)):
            tube('volume_tick',[(r*math.sin(a),-r*math.cos(a)-.0001,z) for a in np.linspace(-.18,.18 if j%2 else .32,24)],.0003,ink,2)

def paddle(tall=False):
    h=.048 if tall else .024;w=.08 if tall else .055
    body=material('pusher_molded_body',(.13,.22,.22),.43)
    rubber=material('pusher_rubber',(.022,.029,.026),.8)
    box('contact_blade',(0,0,h/2),(w,.016,h),body,.002)
    # Stout injected neck and continuously curved thumb grip.
    points=[];uv=[];fs=[];n=48
    for j,t in enumerate(np.linspace(0,1,25)):
        y=-.004-.091*t;rx=.0125*(.95+.05*math.cos(t*math.tau));rz=.008;z=h+.008
        if t>.93:rx*=max(.2,(1-t)/.07)
        for i in range(n):a=i/n*math.tau;points.append((rx*math.cos(a),y,z+rz*math.sin(a)));uv.append((i/n,t))
    for j in range(24):
        for i in range(n):k=j*n+i;q=j*n+(i+1)%n;fs.append((k,q,q+n,k+n))
    fs.extend([tuple(reversed(range(n))),tuple(24*n+i for i in range(n))])
    mesh('molded_grip',points,fs,body,uv,1)
    box('soft_contact_strip',(0,.0081,h/2),(w-.003,.0009,h-.003),rubber,.0004)
    for y in np.linspace(-.025,-.080,10):tube('thumb_grip_rib',[(-.009,y,h+.0145),(0,y,h+.0162),(.009,y,h+.0145)],.00045,rubber,3)

BUILDERS={'locomotive':locomotive,'wagon':wagon,'catch_cup':lambda:handled_bowl(True),'carry_spoon':lambda:handled_bowl(False),'pusher':paddle,'goalkeeper_paddle':lambda:paddle(True)}
