"""Dimensionally faithful CPU geometry previews, explicitly not simulator images."""
from pathlib import Path
import numpy as np


def render(scene, target, title=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from .geometry import rotation
    fig = plt.figure(figsize=(10,6),layout='constrained')
    ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
    polygons, colors = [], []
    supports, support_colors = [], []
    for body in scene.bodies:
        if body.name == 'table': continue
        R = rotation(body.q)
        for p in body.parts:
            if p.kind == 'box':
                from .geometry import SIGNS
                v = SIGNS*np.asarray(p.size)/2
                faces = [[v[i] for i in ids] for ids in [(0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5)]]
            elif p.kind == 'sphere':
                faces=[]; r=p.size[0]
                for u in np.linspace(0,2*np.pi,17)[:-1]:
                    for v in np.linspace(-np.pi/2,np.pi/2,9)[:-1]:
                        faces.append([np.array([r*np.cos(t)*np.cos(s),r*np.sin(t)*np.cos(s),r*np.sin(s)])
                                      for t,s in [(u,v),(u+np.pi/8,v),(u+np.pi/8,v+np.pi/8),(u,v+np.pi/8)]])
            else:
                r,h=p.size; theta=np.linspace(0,2*np.pi,17)[:-1]
                lower=[np.array([r*np.cos(t),r*np.sin(t),-h/2]) for t in theta]
                upper=[np.array([r*np.cos(t),r*np.sin(t),h/2]) for t in theta]
                faces=[lower,upper]+[[lower[i],lower[(i+1)%16],upper[(i+1)%16],upper[i]] for i in range(16)]
            faces=[(np.asarray(f)@rotation(p.q).T+np.asarray(p.center))@R.T+body.position for f in faces]
            if body.name in ('rink','pitch','mat','finish'):
                supports.extend(faces);support_colors.extend([body.color]*len(faces))
            else:
                polygons.extend(faces)
                colors.extend([(*body.color,.12 if body.name.startswith('wall_') else .95)]*len(faces))
    markings, marking_colors = [], []
    def marking(points,color):
        markings.append(points);marking_colors.append(color)
    def rectangle(x0,y0,x1,y1,z,color):
        marking([(x0,y0,z),(x1,y0,z),(x1,y1,z),(x0,y1,z)],color)
    def ring(xy,r,width,z,color):
        angles=np.linspace(0,2*np.pi,97)
        for a,b in zip(angles[:-1],angles[1:]):
            marking([(xy[0]+s*np.cos(t),xy[1]+s*np.sin(t),z)
                     for t,s in [(a,r-width/2),(b,r-width/2),(b,r+width/2),(a,r+width/2)]],color)
    dark=(.035,.045,.055);white=(.89,.89,.83)
    if scene.task=='curling':
        blue=(.055,.25,.54);red=(.72,.08,.08)
        for r,color in zip(scene.parameters['target_radii_m'],[red,dark,blue]):
            ring(scene.parameters['target_center_xy_m'],r,.003,.0082,color)
        rectangle(-.39,-.27,.39,-.267,.0082,blue)
        y=scene.parameters['release_line_y_m']
        rectangle(-.39,y,.39,y+.003,.0082,red)
    elif scene.task=='goalkeeper':
        rectangle(-.36,-.036,.36,-.032,.0082,white)
        goal_y=scene.parameters['goal_y_m']
        rectangle(-.36,goal_y-.0015,.36,goal_y+.0015,.0082,white)
        ring((0,-.034),.075,.002,.0082,white)
    elif scene.task=='push':
        from .dynamic_assets import push_target_outline
        from .dynamic_motion import target_position
        x,y=target_position(scene,0.)
        for x0,y0,x1,y1 in push_target_outline(scene):
            rectangle(x+x0,y+y0,x+x1,y+y1,.0063,white)
    elif scene.task=='carry':
        x,y=scene.parameters['finish_center_xy_m'];sx=sy=.118;w=.002;z=.0062
        for x0,y0,x1,y1 in [(-sx/2,-sy/2,sx/2,-sy/2+w),(-sx/2,sy/2-w,sx/2,sy/2),
                            (-sx/2,-sy/2,-sx/2+w,sy/2),(sx/2-w,-sy/2,sx/2,sy/2)]:
            rectangle(x+x0,y+y0,x+x1,y+y1,z,dark)
    elif scene.task=='rollers':
        p=scene.parameters
        x,y=p['goal_x'],p['goal_y']
        hx,hy=p['goal_half_size']
        green=(.2,.78,.46)
        for edge in (-1,1):
            cx,cy=x+edge*hx,y+edge*hy
            rectangle(cx-.0015,y-hy,cx+.0015,y+hy,.00055,green)
            rectangle(x-hx,cy-.0015,x+hx,cy+.0015,.00055,green)
    if scene.task == 'wipe':
        h=scene.parameters['stain_cell_spacing_m']/2
        faces=[[(x-h,y-h,.0003),(x+h,y-h,.0003),
                (x+h,y+h,.0003),(x-h,y+h,.0003)]
               for x,y in scene.parameters['stains_xy_m']]
        for face in faces:marking(face,(.22,.10,.04))
    # Horizontal supports, their printed markings, then objects above them.
    # Matplotlib's whole-polygon depth average otherwise hides distant ink
    # beneath the near half of its own board. Sort all solid-object faces together.
    if supports:
        ax.add_collection3d(Poly3DCollection(supports,facecolors=support_colors,
                            edgecolors=(.15,.17,.18),linewidths=.25,zorder=1),autolim=False)
    if markings:
        ax.add_collection3d(Poly3DCollection(markings,facecolors=marking_colors,
                            edgecolors='none',zorder=2),autolim=False)
    ax.add_collection3d(Poly3DCollection(polygons,facecolors=colors,
                        edgecolors=[(.15,.17,.18,c[3]) for c in colors],
                        linewidths=.25,zorder=3),autolim=False)
    from .geometry import corners
    pts=np.concatenate([corners(b) for b in scene.bodies if b.name!='table'] + markings)
    lo=pts.min(0)-.025;hi=pts.max(0)+.025;lo[2]=0
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]),
           xlabel='X (m)',ylabel='Y (m)',zlabel='Height above table (m)',
           title=f'{scene.task} | geometry preview' if title is None else title)
    ax.set_box_aspect(hi-lo);ax.view_init(25,-60)
    from matplotlib.ticker import MaxNLocator
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.set_major_locator(MaxNLocator(3))
        axis.labelpad=20
    fig.savefig(target,dpi=160,bbox_inches='tight',pad_inches=.1);plt.close(fig)


def contact_sheet(paths, target):
    from PIL import Image,ImageOps
    canvas=Image.new('RGB',(1600,1440),'white')
    for i,p in enumerate(paths):
        with Image.open(p) as im:
            tile=ImageOps.contain(im.convert('RGB'),(800,480))
            canvas.paste(tile,((i%2)*800,(i//2)*480))
    canvas.save(target)
