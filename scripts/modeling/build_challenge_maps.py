"""Bake the brushed-metal microfinish and printed instrument faces."""
from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from build_surface_maps import write, OUT

font='DejaVuSans.ttf'
try:
    ImageFont.truetype(font,32)
except OSError:
    font='/System/Library/Fonts/Supplemental/Arial.ttf'


def plate(name,bg,ink,text,sub):
    im=Image.new('RGB',(1024,304),bg)
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((6,6,1018,298),radius=15,outline=ink,width=3)
    d.text((46,43),text,font=ImageFont.truetype(font,80),fill=ink)
    d.line((46,163,974,163),fill=ink,width=3)
    d.text((48,193),sub,font=ImageFont.truetype(font,45),fill=ink)
    im.save(OUT/(name+'.png'))


def timber_endgrain():
    rng=np.random.default_rng(1972)
    y,x=np.mgrid[-1:1:512j,-1:1:512j]
    x=x-.12
    y=y+.07
    radius=np.hypot(x*1.05,y)
    angle=np.arctan2(y,x)
    # Growth varies with the season and around a slightly eccentric pith.
    contour=radius*(1+.026*np.sin(3*angle+.4)+.017*np.sin(5*angle-radius))
    rings=contour*10+.22*np.sin(17*contour)+.13*np.sin(29*contour+.8)
    latewood=np.exp(-((np.sin(np.pi*rings)/.38)**2))
    rays=(.5+.5*np.cos(72*angle+2*np.sin(9*angle)))**12
    fibre=gaussian_filter(rng.normal(size=x.shape),(.55,.75))
    light=1-.22*latewood-.042*rays+.045*fibre+.032*np.cos(6*contour)
    rgb=np.clip(light[:,:,None]*np.array([202,157,107]),0,255)
    Image.fromarray(np.rint(rgb).astype('uint8')).save(OUT/'timber_endgrain.png')


def optical_masks():
    # Smooth transverse falloff and slight growth in width along the beam.
    y,x=np.mgrid[0:512,0:256]
    u=(x+.5)/256-.5
    v=(y+.5)/512
    broad=.153+.037*v
    beam=(.62*np.exp(-.5*(u/broad)**2)+.38*np.exp(-.5*(u/.087)**2))
    fade=np.clip(np.minimum(v,1-v)/.025,0,1)
    beam*=fade*fade*(3-2*fade)
    radius=u*u+(v-.5)**2
    spot=.71*np.exp(-90*radius)+.29*np.exp(-25*radius)
    for name,field in [('shaft_falloff',beam),('spot_falloff',spot)]:
        rgba=np.full((*field.shape,4),255,dtype=np.uint8)
        rgba[:,:,3]=np.round(255*field).astype(np.uint8)
        Image.fromarray(rgba).save(OUT/(name+'.png'))


if __name__=='__main__':
    timber_endgrain()
    optical_masks()
    rng=np.random.default_rng(1804)
    brush=gaussian_filter(rng.normal(size=(1024,1024)),(.55,20),mode='wrap')
    brush/=brush.std()
    write('machined_aluminium',brush*.000005,np.clip(.32+.048*brush,.15,.60))
    plate('handling_mark',(196,182,146),(49,53,48),'KEEP UPRIGHT','PRECISION EQUIPMENT')
    plate('optical_mark',(30,44,51),(196,209,204),'COLLIMATOR','OPTICAL BENCH')
    plate('flow_mark',(32,52,56),(199,215,197),'TWIN FEED','GRANULAR METER')
    plate('phase_mark',(34,49,57),(217,208,175),'PHASE LAB','COUPLED OBSERVATION')
    im=Image.new('RGB',(1024,640),(199,204,191));d=ImageDraw.Draw(im)
    cx,cy=512,25
    for r in (422,428):
        points=[(cx+r*math.sin(math.radians(a)),cy+r*math.cos(math.radians(a))) for a in range(-70,71)]
        d.line(points,fill=(58,68,65),width=3)
    for a in range(-70,71,2):
        major=a%10==0
        co,si=math.cos(math.radians(a)),math.sin(math.radians(a))
        d.line((cx+si*427,cy+co*427,cx+si*(393 if major else 412),cy+co*(393 if major else 412)),
               fill=(52,62,61),width=4 if major else 2)
        if major:
            d.text((cx+si*467,cy+co*467),str(abs(a)),anchor='mm',font=ImageFont.truetype(font,26),fill=(52,62,61))
    im.save(OUT/'pendulum_dial.png')
    # Neutral linoleum with dispersed mineral chips at tabletop scale.
    n=2048
    flecks=gaussian_filter(rng.normal(size=(n,n)),.65)
    mottle=gaussian_filter(rng.normal(size=(n,n)),13.)
    gray=128+flecks*5+mottle*37
    worktop=np.clip(gray[:,:,None]+np.array([-5.,2.,1.]),0,255).astype('uint8')
    Image.fromarray(worktop).save(OUT/'worktop_albedo.jpg',quality=94)
