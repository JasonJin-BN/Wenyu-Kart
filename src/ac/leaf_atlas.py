"""Wenyu 0.4.2 cutout branch atlas. API: build() -> 2048x2048 RGBA PIL image.

Top-left pixel origin, 2x2 equal 1024px cells. Per-cell root is (512,1000),
with the final 24 pixels reserved as a transparent bottom gutter. Cell roots
in atlas pixels: (512,1000), (1536,1000), (512,2024), (1536,2024).
Cell UV rectangles (u increases right, v increases DOWN in this image):
(0,0,.5,.5), (.5,0,1,.5), (0,.5,.5,1), (.5,.5,1,1).
Geometry with bottom-left UV origin must invert V at integration, once.
Order: serrated broadleaf, slender willow, compound leaf spray, mixed shrub.

These are procedural, matte, muted grey-green branches, not photographs or
baked trees: thin woody skeleton, individually varied leaf blades/veins,
subtle skyward light and deliberate holes. Transparent pixels retain dark
green RGB; 12px per-cell colour dilation protects filtered cutout boundaries.
No white matte, no RGB premultiplication, no cross-cell colour borrowing.
Generate mipmaps with alpha-aware colour filtering and coverage preservation;
keep a small UV gutter at integration. Do not JPEG the atlas or drop its alpha.
No import-time work, dependencies beyond existing NumPy/Pillow, or file writes.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time

import numpy as np
from PIL import Image, ImageDraw

__all__ = ['build']
SIZE = 2048
CELL_SIZE = 1024
ROOT_LOCAL = (512, 1000)
CELL_NAMES = ('broadleaf', 'willow', 'compound', 'shrub')
CELL_ROOTS = ((512, 1000), (1536, 1000), (512, 2024), (1536, 2024))


def _curve(points, steps=28):
    p = np.asarray(points, dtype=float)
    t = np.linspace(0, 1, steps)[:, None]
    return (1-t)**3*p[0] + 3*(1-t)**2*t*p[1] + 3*(1-t)*t*t*p[2] + t**3*p[3]


def _line(draw, points, fill, width=1., scale=2):
    draw.line([(round(x*scale), round(y*scale)) for x, y in points],
              fill=fill, width=max(1, round(width*scale)), joint='curve')


def _leaf(draw, base, angle, length, width, colour, rng, serrated=False, scale=2):
    # Petiole-to-tip lens, asymmetrical midrib, slight toothed outline, never ellipses.
    if not (32 < base[0] < 992 and 32 < base[1] < 980):
        return
    axis=np.array([math.cos(angle),math.sin(angle)]);side=np.array([-axis[1],axis[0]])
    bend=rng.uniform(-.13,.13)*length
    def pos(t,w):
        return base+axis*(t*length)+side*(w+bend*math.sin(math.pi*t))
    left=[];right=[]
    for i,t in enumerate(np.linspace(0,1,9)):
        profile=math.sin(math.pi*t)**.86
        tooth=(.90 if i%2 else 1.08) if serrated else rng.uniform(.93,1.05)
        left.append(pos(t,width*.5*profile*tooth))
        right.append(pos(t,-width*.5*profile*rng.uniform(.84,1.03)))
    outline=left+right[::-1]
    if any(not(20 < x < 1004 and 20 < y < 994) for x,y in outline):return
    draw.polygon([(round(x*scale),round(y*scale)) for x,y in outline],fill=(*colour,255))
    # Gentle leaf-side tone, no shiny white streak or black AO outline.
    shade=tuple(max(25,int(c*.89)) for c in colour)
    mid=[pos(t,0) for t in np.linspace(0,1,9)]
    draw.polygon([(round(x*scale),round(y*scale)) for x,y in mid+right[::-1]],fill=(*shade,255))
    vein=tuple(min(155,int(c*.96+6)) for c in colour)
    _line(draw,[pos(.05,0),pos(.48,0),pos(.88,0)],(*vein,175),.42,scale)
    if length>20 and rng.random()<.30:
        for t in (.32,.56):
            for sign in (-1,1):
                _line(draw,[pos(t,0),pos(min(.92,t+.16),sign*width*.29)],(*vein,105),.25,scale)


def _dilate_rgb(cell, pixels=12):
    rgba=np.array(cell)
    alpha=rgba[:,:,3].copy()
    valid=alpha>32
    rgb=rgba[:,:,:3].copy()
    # Propagate actual edge colours into transparent texels, cell-local only.
    for _ in range(pixels):
        old=valid.copy();oldrgb=rgb.copy()
        for axis,shift in ((0,-1),(0,1),(1,-1),(1,1)):
            neighbours=np.roll(old,shift,axis)
            if axis==0:neighbours[0 if shift==1 else -1,:]=False
            else:neighbours[:,0 if shift==1 else -1]=False
            fill=(~valid)&neighbours
            moved=np.roll(oldrgb,shift,axis)
            rgb[fill]=moved[fill];valid[fill]=True
    rgba[:,:,:3]=rgb;rgba[:,:,3]=alpha
    return Image.fromarray(rgba)


def _cell(kind):
    rng=random.Random(420881+kind*181)
    scale=2
    canvas=Image.new('RGBA',(CELL_SIZE*scale,CELL_SIZE*scale),(64,83,59,0))
    draw=ImageDraw.Draw(canvas)
    root=np.array(ROOT_LOCAL,dtype=float)
    lean=(-85,65,-35,105)[kind]
    trunk=_curve([root,root+[-35,-250],np.array([512+lean,400]),np.array([512+lean,150])],64)
    # Draw branch hierarchy first, so leaves naturally break up the thin skeleton.
    branches=[]
    for j in range(13 if kind!=3 else 16):
        t=.19+j*(.69/(12 if kind!=3 else 15))
        idx=int(t*(len(trunk)-1));start=trunk[idx]
        side=-1 if j%2==0 else 1
        reach=(245 if kind==1 else 305)*math.sin(t*math.pi)**.8*rng.uniform(.73,1.10)
        dy=-(100 if kind==1 else 160)*rng.uniform(.65,1.2)
        end=start+np.array([side*reach,dy])
        branch=_curve([start,start+[side*reach*.32,-80],end+[-side*reach*.25,-20 if kind==1 else 35],end],32)
        branches.append(branch)
    _line(draw,trunk,(88,77,59,255),3.0,scale)
    for j,branch in enumerate(branches):
        _line(draw,branch,(83+rng.randrange(-4,5),76,58,255),rng.uniform(.9,1.7),scale)
        for node in range(7,31,3 if kind==1 else 4):
            origin=branch[node]
            tangent=branch[min(node+1,31)]-branch[max(0,node-1)]
            ang=math.atan2(tangent[1],tangent[0])
            sign=-1 if (node+j)%2 else 1
            shoot_angle=ang+sign*rng.uniform(.65,1.22)
            shoot_len=rng.uniform(48,100)*(1.12 if kind==2 else 1)
            end=origin+shoot_len*np.array([math.cos(shoot_angle),math.sin(shoot_angle)])
            shoot=_curve([origin,origin+(end-origin)*.35+[0,-9],end+[0,-6],end],12)
            _line(draw,shoot,(86,80,61,245),.65,scale)
            for k in range(2,12):
                if rng.random()<(.19 if kind==3 else .10):continue
                point=shoot[k]
                local=shoot[min(k+1,11)]-shoot[max(k-1,0)]
                axis=math.atan2(local[1],local[0])
                leafside=-1 if k%2 else 1
                angle=axis+leafside*rng.uniform(.55,1.05)+( .48 if kind==1 else -.07)
                length=rng.uniform(22,39) if kind==1 else rng.uniform(19,34) if kind==0 else rng.uniform(15,26)
                width=length*(rng.uniform(.18,.28) if kind==1 else rng.uniform(.43,.64) if kind in (0,3) else rng.uniform(.35,.47))
                light=.88+.16*(1-point[1]/1024)+rng.uniform(-.07,.08)
                base=np.array([(74,96,65),(78,98,72),(81,101,69),(83,101,70)][kind])
                tint=rng.uniform(-5,5)*np.array([1.,.55,.65])
                colour=tuple(np.clip(np.rint(base*light+tint),35,142).astype(int))
                _leaf(draw,point,angle,length,width,colour,rng,serrated=kind in (0,3),scale=scale)
    # A few terminal leaves obscure clipped branch ends without closing canopy gaps.
    for branch in branches:
        point=branch[-1]
        _leaf(draw,point,-math.pi*.55+rng.uniform(-.7,.7),rng.uniform(23,36),12,(79,99,67),rng,kind==0,scale)
    # Add low-amplitude film-like leaf variation, not full-image colour noise in alpha.
    image=canvas.resize((CELL_SIZE,CELL_SIZE),Image.Resampling.LANCZOS)
    rgba=np.array(image)
    noise=np.random.default_rng(42001+kind).normal(0,1.2,(CELL_SIZE,CELL_SIZE)).astype(np.float32)
    mask=rgba[:,:,3]>32
    for c in range(3):
        channel=rgba[:,:,c].astype(np.float32);channel[mask]+=noise[mask]
        rgba[:,:,c]=np.clip(np.rint(channel),0,255).astype(np.uint8)
    # RGB is straight/unassociated alpha; restore dark chroma where resize made it black.
    rgba[rgba[:,:,3]==0,:3]=(64,83,59)
    return _dilate_rgb(Image.fromarray(rgba))


def build():
    """Return deterministic 2048-square straight-alpha RGBA atlas, no file I/O."""
    atlas=Image.new('RGBA',(SIZE,SIZE),(64,83,59,0))
    for kind in range(4):
        atlas.paste(_cell(kind),((kind%2)*CELL_SIZE,(kind//2)*CELL_SIZE))
    return atlas


def _self_test():
    started=time.perf_counter();image=build();a=np.asarray(image)
    assert image.tobytes()==build().tobytes(),'Atlas is not deterministic'
    assert image.mode=='RGBA' and image.size==(2048,2048)
    records=[]
    for kind in range(4):
        x,y=(kind%2)*1024,(kind//2)*1024;cell=a[y:y+1024,x:x+1024]
        alpha=cell[:,:,3];visible=alpha>64;coverage=float(visible.mean())
        assert .05<coverage<.65
        assert np.all(alpha[:12]==0) and np.all(alpha[:,:12]==0)
        assert np.all(alpha[-12:]==0) and np.all(alpha[:,-12:]==0)
        assert np.any(alpha[990:1005,505:519]>64),'Root missing'
        assert np.all(cell[alpha==0,:3]<170),'Bright transparent matte'
        assert np.max(cell[:,:,:3][(alpha>0)&(alpha<64)])<170,'Bright alpha fringe'
        # Straight-alpha image must be safe over both dark and light backgrounds.
        for background in ((20,24,21,255),(180,185,180,255)):
            bg=Image.new('RGBA',(1024,1024),background)
            bg.alpha_composite(Image.fromarray(cell))
            mip=bg.resize((128,128),Image.Resampling.BOX)
            assert np.asarray(mip)[:,:,:3].max()<200,'Bright filtered fringe'
        assert np.any((alpha>0)&(alpha<255)),'No antialiased boundary'
        rgb=cell[:,:,:3][visible].astype(float);sat=(rgb.max(1)-rgb.min(1))/np.maximum(rgb.max(1),1)
        assert sat.mean()<.42 and np.max(rgb)<170
        records.append(dict(name=CELL_NAMES[kind],root_atlas=CELL_ROOTS[kind],coverage_pct=100*coverage,
                            mean_visible_rgb=rgb.mean(0).round(2).tolist(),mean_hsv_saturation=float(sat.mean())))
    print(json.dumps(dict(status='PASS',build_seconds=round(time.perf_counter()-started,3),
                          deterministic=True,straight_alpha=True,colour_dilation_pixels=12,
                          cells=records,sha256=hashlib.sha256(image.tobytes()).hexdigest(),files_written=0),indent=2))


if __name__=='__main__':_self_test()
