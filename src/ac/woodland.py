"""0.4.2 woodland: explicit metre-scale UV, cutout leaves, spatially batched LOD.

build(m) returns Blender/Z-up render packets. It never mutates m.geo: retain
Trunks for the existing collision provider, hiding only its old visual mesh.
leaf_atlas.build(): RGBA 2048-square, top-left 2x2, branch roots bottom-centre.
No file writes, game configuration or changes to global random generators.
"""
from collections import defaultdict
from functools import lru_cache
import math
import struct
import numpy as np
from PIL import Image

BARK='WoodlandBark'
LEAVES='WoodlandLeaves'
MATERIALS=frozenset({BARK,LEAVES})
LOD_RANGES=((0.,95.),(95.,260.),(260.,1200.))
LOD_NAMES=('near','mid','far')
CELL_METRES=64.
ALPHA_REF=.5
ATLAS_SIZE=2048
WIND=dict(enabled=False,native_shader='ksPerPixelAT',
          reason='No verified generic KN5 leaf-wind parameter/anchor contract; no guessed config',
          candidate='Verified CSP shader-replacement syntax is not a verified wind/anchor contract')


def _unit(v):
    v=np.asarray(v,dtype=float)
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def _rows(pos,normals,uv,tangent):
    return np.concatenate([pos,normals,uv,tangent],axis=-1).astype(np.float32)


def _tube(a,b,ra,rb,sides):
    a,b=np.asarray(a),np.asarray(b)
    axis=_unit(b-a);length=float(np.linalg.norm(b-a))
    right=np.cross(axis,[0.,0.,1.])
    if np.linalg.norm(right)<1e-5:right=np.cross(axis,[0.,1.,0.])
    right=_unit(right);other=np.cross(axis,right)
    theta=np.arange(sides+1)*(2*np.pi/sides)
    radial=np.cos(theta)[:,None]*right+np.sin(theta)[:,None]*other
    normal=_unit(radial+axis*((ra-rb)/length))
    tangent=-np.sin(theta)[:,None]*right+np.cos(theta)[:,None]*other
    repeats=max(1,round(2*np.pi*(ra+rb)*.5/.55))
    u=np.arange(sides+1)*repeats/sides
    lower=_rows(a+ra*radial,normal,np.c_[u,np.zeros(sides+1)],tangent)
    upper=_rows(b+rb*radial,normal,np.c_[u,np.full(sides+1,-length/1.8)],tangent)
    q=np.stack([lower[:-1],lower[1:],upper[1:],upper[:-1]],axis=1)
    return q[:,[0,1,2,0,2,3]].reshape(-1,3,11)


def _leaf_card(center,rx,ry,rz,index,card,bent):
    rng=np.random.default_rng(4207001+index*1777+card*787)
    phi=(index*2.399963+card*np.pi/3)%(2*np.pi)+rng.uniform(-.16,.16)
    right=np.array([math.cos(phi),math.sin(phi),0.])
    # Visible atlas clusters occupy about 65% of cell width, not a full card.
    # Compensate that transparent gutter so crowns retain their old volume.
    height=1.70*rz;wide=3.0*math.sqrt(rx*ry)*rng.uniform(.90,1.07)
    lean=rng.uniform(-.12,.12,2)*min(rx,ry)/max(height,.1)
    up=_unit([*lean,1.]);face=_unit(np.cross(right,up));up=_unit(np.cross(face,right))
    root=np.asarray(center)+np.r_[rng.uniform(-.12,.12,2)*min(rx,ry),0.]-up*(height*.5)
    bend=min(.12*min(rx,ry),height*.09)*rng.uniform(.5,1.) if bent else 0.
    cell=(index*7+card*3)%4;row,col=divmod(cell,2);pad=8/ATLAS_SIZE
    u0,u1=col*.5+pad,(col+1)*.5-pad
    v0,v1=row*.5+pad,(row*1024+1000)/ATLAS_SIZE
    levels=(0.,.5,1.) if bent else (0.,1.);bands=[]
    for t in levels:
        middle=root+up*(height*t)+face*(bend*math.sin(np.pi*t))
        n=_unit(face-up*(bend*np.pi*math.cos(np.pi*t)/max(height,.1)))
        p=np.stack([middle-right*wide*.5,middle+right*wide*.5])
        uv=np.array([[u0,v1+(v0-v1)*t],[u1,v1+(v0-v1)*t]])
        bands.append(_rows(p,np.tile(n,(2,1)),uv,np.tile(right,(2,1))))
    q=np.stack([np.stack([lo[0],lo[1],hi[1],hi[0]]) for lo,hi in zip(bands,bands[1:])])
    front=q[:,[0,1,2,0,2,3]].reshape(-1,3,11)
    back=front[:,[0,2,1]].copy();back[:,:,3:6]*=-1
    return np.concatenate([front,back])


def canopy_records(m):
    """Own copied records; supply high, compact crowns for orphan source trunks.

    Original keep-outs rejected whole crowns for 41 retained trunk objects.
    Do not move those trunks/collisions or add low foliage to a road: fallback
    clusters are compact and their lowest card root stays at least 3.6 m high.
    """
    trees=list(getattr(m,'_vegetation_trees',()))
    records=list(getattr(m,'_vegetation_records',()))
    if not trees or not records:raise ValueError('Existing tree/clump records required')
    bases=np.asarray([t[0] for t in trees]);assigned=defaultdict(list)
    for record in records:
        if record[0]=='crown':
            owner=int(np.argmin(np.sum((bases-np.asarray(record[1])[:2])**2,axis=1)))
            assigned[owner].append(record)
    orphans=[i for i in range(len(trees)) if not assigned[i]]
    for i in orphans:
        xy,height,width,*_=trees[i];r=min(.95,max(.58,width*.28))
        phase=i*2.399963
        for j,f in enumerate((.76,.87,.96)):
            a=phase+j*2*np.pi/3
            center=np.array([*(xy+r*.25*np.array([np.cos(a),np.sin(a)])),max(height*f,3.6+.85*height*.13)])
            record=('crown',tuple(center),r*1.45,r,r*.90,height*.13,'Leaf')
            records.append(record);assigned[i].append(record)
    return trees,records,assigned,orphans


def build(m):
    """Render-only; original low-poly trees stay available to collision code."""
    trees,records,assigned,orphans=canopy_records(m)
    build.last_audit=dict(source_trees=len(trees),orphan_trunks_repaired=len(orphans),
                          crown_records_per_tree=[len(assigned[i]) for i in range(len(trees))],
                          aggregate_support='mid/far whole-crown cutouts, not an opaque hull')
    batches=defaultdict(list)
    def put(center,lod,part,rows):
        cell=tuple(np.floor(np.asarray(center[:2])/CELL_METRES).astype(int))
        batches[(cell,lod,part)].append(rows)
    for index,(xy,height,width,*_) in enumerate(trees):
        rng=np.random.default_rng(4201701+index*1711)
        pose=index%4;az=rng.uniform(0,2*np.pi)
        lean=width*(.13 if pose==0 else .30)*np.array([np.cos(az),np.sin(az)])
        # Enclose original .28 x .31 m trunk collision through .62*height.
        # Only the leader above .64*height leans: no invisible offset blocker.
        points=np.array([[*xy,-.14],[*xy,height*.30],[*xy,height*.64],
                         [*(xy+lean*.58),height*.81],[*(xy+lean),height*.99]])
        radii=[max(.26,width*.10),.250,.245,.125,.035]
        primary=[(points[i],points[i+1],radii[i],radii[i+1]) for i in range(4)]
        branches=[];choices=assigned[index];count=7 if pose in (1,3) else 6
        for j in range(count):
            f=.43+.32*(j+.5)/count
            start=np.array([*xy,height*f]);start[:2]+=lean*max(0,f-.64)
            if choices:
                rec=choices[(j+index)%len(choices)]
                end=np.asarray(rec[1]).copy();end[2]-=.85*rec[5]
            else:
                a=az+j*2.399963
                end=np.array([*(xy+width*.62*np.array([np.cos(a),np.sin(a)])),height*(.68+.21*j/count)])
            if np.linalg.norm(end-start)<.15:continue
            middle=(start+end)*.5;middle[2]+=.10*np.linalg.norm(end[:2]-start[:2])
            branches.append((start,middle,end,rng.uniform(.065,.105),.018))
        if pose==3:
            fork=np.array([*(xy-lean*.65+width*.28*np.array([-np.sin(az),np.cos(az)])),height*.94])
            middle=(points[2]+fork)*.5;middle[2]+=height*.03
            branches.insert(0,(points[2],middle,fork,.13,.035))
        for lod,sides in enumerate((8,6,6)):
            core=primary if lod==0 else [(points[0],points[2],radii[0],radii[2]),(points[2],points[4],radii[2],radii[4])]
            for a,b,ra,rb in core:put(xy,lod,'Bark',_tube(a,b,ra,rb,sides))
            chosen=branches if lod==0 else branches[::2] if lod==1 else branches[:1]
            for a,b,c,ra,rc in chosen:
                if lod==0:
                    put(xy,lod,'Bark',_tube(a,b,ra,(ra+rc)*.5,sides))
                    put(xy,lod,'Bark',_tube(b,c,(ra+rc)*.5,rc,max(5,sides-2)))
                else:put(xy,lod,'Bark',_tube(a,c,ra,rc,sides))
    for index,(layer,center,radius,rx,ry,rz,material) in enumerate(records):
        near=(0,1,2,3,4,5) if layer=='crown' else (0,1,2,3)
        levels=(near,(0,1,2,4) if layer=='crown' else (0,1,2),(0,2,4) if layer=='crown' else (0,2))
        for lod,cards in enumerate(levels):
            for card in cards:put(center,lod,'Leaves',_leaf_card(center,rx,ry,rz,index,card,lod==0))
    # At mid/far distances, individual twig cards become sub-pixel before
    # the trunk does. Three broad, genuinely cutout whole-crown supports keep
    # the canopy silhouette; they use the SAME artist atlas and matte material.
    for i in range(len(trees)):
        crowns=assigned[i]
        lo=np.min([np.asarray(r[1])-[r[3],r[4],r[5]] for r in crowns],axis=0)
        hi=np.max([np.asarray(r[1])+[r[3],r[4],r[5]] for r in crowns],axis=0)
        center=(lo+hi)*.5;rx,ry=np.maximum((hi[:2]-lo[:2])*.5,.5);rz=max((hi[2]-lo[2])/1.70,.6)
        for lod in (1,2):
            for card in (0,2,4):
                put(center,lod,'Leaves',_leaf_card(center,rx,ry,rz,len(records)+i,card,False))
    bounds={}
    for (cell,lod,part),parts in batches.items():
        p=np.concatenate(parts)[:,:,:3].reshape(-1,3);lo,hi=p.min(0),p.max(0)
        if cell in bounds:
            old_lo,old_hi=bounds[cell];lo=np.minimum(lo,old_lo);hi=np.maximum(hi,old_hi)
        bounds[cell]=(lo,hi)
    result={}
    for (cell,lod,part),parts in sorted(batches.items()):
        lo,hi=bounds[cell];centre=(lo+hi)*.5;radius=float(np.linalg.norm(hi-lo)*.5+.05)
        name=f'VIS_Woodland_{part}_{LOD_NAMES[lod]}_x{cell[0]:+03}_y{cell[1]:+03}'
        result[name]=dict(rows=np.concatenate(parts).reshape(-1,11),material=BARK if part=='Bark' else LEAVES,
                          lod=LOD_RANGES[lod],bounds=(centre,radius),shadow=lod<2)
    return result


@lru_cache(maxsize=1)
def leaf_image():
    from leaf_atlas import build as build_leaf_atlas
    image=build_leaf_atlas()
    if not isinstance(image,Image.Image) or image.mode!='RGBA' or image.size!=(ATLAS_SIZE,ATLAS_SIZE):
        raise ValueError('leaf_atlas.build() must return RGBA 2048-square PIL image')
    return image


def bark_texture():
    rng=np.random.default_rng(420771);size=512
    x=np.arange(size,dtype=np.float32)[None,:]/size;y=np.arange(size,dtype=np.float32)[:,None]/size
    fine=rng.normal(size=(size,size)).astype(np.float32)
    warp=1.2*np.sin(2*np.pi*(3*x+2*y))+.45*np.sin(2*np.pi*(7*x-y))
    ridges=np.cos(2*np.pi*37*x+warp)
    valleys=np.maximum(ridges-.45,0)*12
    broken=np.sin(2*np.pi*(113*x+5*y))*np.sin(2*np.pi*(11*x+19*y))
    tone=-valleys+broken*1.4+fine*1.4+2*np.sin(2*np.pi*(4*x-y))
    rgb=np.array([78.,70.,57.])+tone[:,:,None]*np.array([1.,.94,.83])
    return Image.fromarray(np.rint(rgb).clip(25,118).astype(np.uint8))


def _filtered_coverage(alpha,gain):
    """Measure native-style bilinear alpha, not just stored texel centres."""
    image=Image.fromarray(np.clip(alpha*gain,0,1).astype(np.float32))
    n=alpha.shape[0];size=max(32,n*4)
    filtered=np.asarray(image.resize((size,size),Image.Resampling.BILINEAR))
    return float(np.mean(filtered>=ALPHA_REF))


def _coverage(alpha,target):
    if not 0<target<1:return alpha
    n=alpha.shape[0];lo,hi=.25,64.
    # Detailed levels already have large coherent clusters. Coarse levels
    # must preserve threshold coverage AFTER actual bilinear filtering.
    for _ in range(16):
        gain=(lo+hi)*.5
        area=_filtered_coverage(alpha,gain) if n<=128 else float(np.mean(alpha*gain>=ALPHA_REF))
        if area<target:lo=gain
        else:hi=gain
    return np.clip(alpha*((lo+hi)*.5),0,1)


def leaf_dds():
    """Independent atlas-cell alpha coverage and premultiplied-colour mips.

    No RGB gamma/white lift, cross-species bleed, black fringes or amplified
    opaque 1x1 tail. Base alpha remains the artist's original coverage.
    """
    raw=np.asarray(leaf_image(),dtype=np.float32)/255.
    cells=np.stack([raw[y:y+1024,x:x+1024].copy() for y in (0,1024) for x in (0,1024)])
    del raw
    coverage=np.mean(cells[:,:,:,3]>=ALPHA_REF,axis=(1,2))
    if np.any(coverage<.01) or np.any(coverage>.80):raise ValueError('Empty or rectangular opaque atlas cell')
    pack=lambda f,*v:struct.pack('<'+f,*v);levels=ATLAS_SIZE.bit_length()
    data=bytearray(b'DDS '+pack('7I',124,0x2100f,ATLAS_SIZE,ATLAS_SIZE,ATLAS_SIZE*4,0,levels)+bytes(44)+pack('8I',32,65,0,32,0xff0000,0xff00,0xff,0xff000000)+pack('5I',0x401008,0,0,0,0))
    for level in range(levels-1):
        n=cells.shape[1];rgba=cells.copy()
        for i in range(4):
            a=rgba[i,:,:,3]
            mean=(rgba[i,:,:,:3]*a[:,:,None]).sum((0,1))/max(float(a.sum()),1e-8)
            rgba[i,:,:,:3][a<1e-6]=mean
            if level and n>=2:rgba[i,:,:,3]=_coverage(a,coverage[i])
            elif n==1:rgba[i,:,:,3]=0.
        joined=np.concatenate([np.concatenate([rgba[0],rgba[1]],axis=1),np.concatenate([rgba[2],rgba[3]],axis=1)],axis=0)
        encoded=np.rint(joined*255).clip(0,255).astype(np.uint8)
        data+=encoded[:,:,[2,1,0,3]].tobytes()
        if n>1:
            alpha=cells[:,:,:,3:4];premul=cells[:,:,:,:3]*alpha
            down_a=alpha.reshape(4,n//2,2,n//2,2,1).mean((2,4))
            down_rgb=premul.reshape(4,n//2,2,n//2,2,3).mean((2,4))/np.maximum(down_a,1e-8)
            cells=np.concatenate([down_rgb,down_a],axis=3)
    rgb=np.rint(cells[:,:,:,:3].mean((0,1,2))*255).clip(0,255).astype(np.uint8)
    data+=bytes([int(rgb[2]),int(rgb[1]),int(rgb[0]),0])
    return data


def _self_test():
    import sys,json,hashlib
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).parent.parent/'public_ride'))
    import model as m
    before={k:(len(v[0]),len(v[1])) for k,v in m.geo.items()}
    packets=build(m);totals={x:0 for x in LOD_NAMES}
    for name,p in packets.items():
        assert name.startswith('VIS_Woodland_') and p['material'] in MATERIALS
        rows=p['rows'];t=rows[:,:3].reshape(-1,3,3);n=rows[:,3:6].reshape(-1,3,3)
        assert np.isfinite(rows).all() and np.allclose(np.linalg.norm(n,axis=2),1,atol=1e-5)
        cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        assert np.all(np.linalg.norm(cross,axis=1)>1e-9)
        assert np.all(np.sum(cross*n.sum(1),axis=1)>0)
        assert np.max(abs(np.sum(rows[:,3:6]*rows[:,8:11],axis=1)))<1e-5
        centre,radius=p['bounds'];assert np.linalg.norm(rows[:,:3]-centre,axis=1).max()<=radius
        for level in LOD_NAMES:
            if '_'+level+'_' in name:totals[level]+=len(rows)//3
    assert before=={k:(len(v[0]),len(v[1])) for k,v in m.geo.items()}
    print(json.dumps(dict(status='PASS',packets=len(packets),triangles_by_lod=totals,wind=WIND,
                          canopy_audit=build.last_audit,bark_sha256=hashlib.sha256(bark_texture().tobytes()).hexdigest(),files_written=0),indent=2))


if __name__=='__main__':_self_test()
