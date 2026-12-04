"""Bake original, tileable micro-surface normal/roughness maps.

Run with the development Python environment. Height amplitudes are in metres;
the maps represent a 10 cm square. These change light response, never contact.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

OUT=Path(__file__).resolve().parents[2]/'agentbenchmark/visual_assets/pbr'
SIZE=1024
PITCH=.10/SIZE


def field(rng,sigma):
    a=gaussian_filter(rng.normal(size=(SIZE,SIZE)),sigma,mode='wrap')
    return a/max(float(a.std()),1e-9)


def write(name,height,roughness):
    dx=(np.roll(height,-1,axis=1)-np.roll(height,1,axis=1))/(2*PITCH)
    dy=(np.roll(height,-1,axis=0)-np.roll(height,1,axis=0))/(2*PITCH)
    # Image rows point down; OpenGL tangent +V points up.
    normal=np.stack([-dx,dy,np.ones_like(height)],axis=-1)
    normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    Image.fromarray(np.round((normal*.5+.5)*255).astype('uint8')).save(OUT/(name+'_nor_gl.png'))
    Image.fromarray(np.round(np.clip(roughness,0,1)*255).astype('uint8')).save(OUT/(name+'_rough.png'))


def write_kraft():
    rng=np.random.default_rng(835)
    variation=field(rng,(1.5,4))*.028+field(rng,17)*.018+field(rng,1)*.018
    reflectance=(1+variation[:,:,None])*np.array([.76,.59,.39])
    Image.fromarray(np.round(255*np.clip(reflectance,0,1)).astype('uint8')).save(
        OUT/'kraft_diff.jpg',quality=92)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(318)
    fibers=Image.new('F',(SIZE,SIZE));draw=ImageDraw.Draw(fibers)
    for _ in range(18000):
        x,y=rng.uniform(0,SIZE,2);angle=rng.uniform(0,2*np.pi);length=rng.uniform(2,13)
        ex,ey=x+length*np.cos(angle),y+length*np.sin(angle);value=float(rng.uniform(.3,1))
        for sx in (-SIZE,0,SIZE):
            for sy in (-SIZE,0,SIZE):draw.line((x+sx,y+sy,ex+sx,ey+sy),fill=value,width=1)
    pulp=gaussian_filter(np.asarray(fibers),.65,mode='wrap')
    height=pulp*.000025+field(rng,2)*.000005+field(rng,12)*.000008
    write('pressed_pulp',height,.91+field(rng,2)*.025)
    grain=field(rng,1.4)
    write('pebbled_leather',np.tanh(grain)*.000007+field(rng,7)*.000003,.55+grain*.035)
    write('molded_polymer',field(rng,.8)*.0000015,.43+field(rng,1)*.018)
    write_kraft()


if __name__=='__main__':main()
