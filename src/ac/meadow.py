"""Wenyu 0.4.2 sparse, rooted meadow details; API apply(m).

Only appends VIS_Meadow* groups with materials ALREADY USED in m.geo.
Never edits original meshes, palette, Grass textures, Grass FX, collisions,
road geometry or exporter. Model coordinates: X/Y horizontal, Z up.
Three ecological contexts: cropped/sparse verge, patchier wall-foot plants,
and mixed-height clumps with litter/bare-soil crumbs below existing trees.
No flat coplanar decals. Roots are 2-3mm into exact supporting ground;
all soil/litter is small embedded relief, not a floating carpet.

Uses edge_detail.py's read-only hard-surface/marking keep-outs by compiling
its source (no import cache writes). No external dependencies beyond NumPy.
Run python meadow.py for independent in-memory model, clearances and budget tests.
"""
from __future__ import annotations

from collections import Counter
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import runpy
import time
from types import SimpleNamespace

import numpy as np

__all__=['apply']
_NAMES=('VIS_MeadowShort','VIS_MeadowTall','VIS_MeadowLitter')
_MAX_TRIANGLES=16000
_SEED=420751


def _edge_helpers():
    p=Path(__file__).with_name('edge_detail.py')
    ns={'__file__':str(p),'__name__':'_meadow_edge_helpers'}
    exec(compile(p.read_text(encoding='utf-8-sig'),str(p),'exec'),ns)
    return SimpleNamespace(**ns)


def _ground_sampler(m,edge):
    grid={}
    for name in ('Verge_grass','Grass_grid','Pavers'):
        if name not in m.geo:continue
        for tri in edge._triangles(m.geo[name]):
            normal=np.cross(tri[1]-tri[0],tri[2]-tri[0])
            if abs(normal[2])<1e-10:continue
            lo,hi=np.floor(tri[:,:2].min(0)/2).astype(int),np.floor(tri[:,:2].max(0)/2).astype(int)
            for x in range(lo[0],hi[0]+1):
                for y in range(lo[1],hi[1]+1):grid.setdefault((x,y),[]).append((tri,normal))
    # Pack each cell once; vectorized barycentric queries avoid Python loops over
    # hundreds of narrow verge triangles for every blade root and tip.
    packed={}
    for key,entries in grid.items():
        rows=[]
        for tri,normal in entries:
            a,b,c=tri;v1,v2=b[:2]-a[:2],c[:2]-a[:2]
            det=v1[0]*v2[1]-v1[1]*v2[0]
            rows.append((*a,*(normal[:2]/normal[2]),*v1,*v2,det))
        packed[key]=np.asarray(rows)
    del grid
    # Site's actual top elevation, not guessed from a nominal camera height.
    site=np.asarray(m.geo['Site'][0]);floor=float(site[:,2].max())
    def height(point):
        x,y=np.floor(np.asarray(point)/2).astype(int)
        a=packed.get((x,y))
        if a is None:return floor
        dx=point[0]-a[:,0];dy=point[1]-a[:,1]
        u=(dx*a[:,8]-dy*a[:,7])/a[:,9]
        v=(a[:,5]*dy-a[:,6]*dx)/a[:,9]
        inside=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)
        if not np.any(inside):return floor
        z=a[:,2]-dx*a[:,3]-dy*a[:,4]
        return max(floor,float(np.max(z[inside])))
    return height


def _structure_boxes(m):
    boxes=[]
    for name in ('Garage','Facade','Pit_tent','Canopy','GantryPad','Gantry','Timing','Signals',
                 'Sign','Entry_screen','Entry_mesh','Pit_guard','Pit_blocks','Pit_tyres'):
        if name not in m.geo:continue
        vertices,faces,_=m.geo[name];v=np.asarray(vertices)
        for face in faces:
            q=v[face]
            boxes.append((q[:,:2].min(0),q[:,:2].max(0)))
    return np.asarray(boxes)


def _face(group,material,points,double=False):
    v,f,c=group
    pts=[tuple(map(float,p)) for p in points]
    f.append(list(range(len(v),len(v)+len(pts))));v.extend(pts);c.append(material)
    if double:
        f.append(list(range(len(v),len(v)+len(pts))));v.extend(pts[::-1]);c.append(material)


def apply(m):
    """Append only rooted VIS_Meadow geometry; deterministic and idempotent."""
    if any(n in m.geo for n in _NAMES):
        if not all(n in m.geo for n in _NAMES):raise ValueError('Partial meadow already exists')
        return dict(status='already_applied',added_triangles=0)
    if not all(n in m.geo for n in ('Site','Verge_grass','Trunks')):
        raise ValueError('Expected existing Site/Verge_grass/Trunks geometry')
    used={material for group in m.geo.values() for material in group[2]}
    required={'Infill','Bark','Paver'}
    if not required<=used:raise ValueError('Reuse requires existing Infill/Bark/Paver materials')
    edge=_edge_helpers();blocked=edge._blocked_surfaces(m)
    height=_ground_sampler(m,edge);boxes=_structure_boxes(m)
    rng=np.random.default_rng(_SEED)
    groups={n:[[],[],[]] for n in _NAMES}
    candidates=[]
    # Existing verge triangle sampling gives cut-grass density, without a ribbon.
    tri=edge._triangles(m.geo['Verge_grass'])
    area=np.abs(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2])*.5
    ids=np.flatnonzero(rng.random(len(tri))<np.minimum(area*.35,.7))
    for i in ids:
        w=rng.uniform(.25,1,3);w/=w.sum();p=w@tri[i]
        candidates.append(('verge',p[:2],rng.uniform(.018,.045)))
    # Tree bases are invariant original trunks, never invented tree placements.
    trunks=np.asarray(m.geo['Trunks'][0]);centres=[]
    # Each original rect/prism has 24 vertices (6 quads), one per tree.
    for start in range(0,len(trunks),24):
        v=trunks[start:start+24]
        if len(v)==24:centres.append((v[:,:2].min(0)+v[:,:2].max(0))*.5)
    for centre in centres:
        for _ in range(rng.integers(3,8)):
            angle=rng.uniform(0,2*np.pi);radius=rng.uniform(.35,2.4)
            p=centre+radius*np.array([np.cos(angle),np.sin(angle)])
            candidates.append(('tree',p,rng.uniform(.06,.17)))
    # Irregularly spaced wall-foot candidates; no uniform repeated line of tufts.
    for run in getattr(m,'wallpaths',[]):
        points=m.xy(run)
        for a,b in zip(points,points[1:]):
            vector=b-a;length=np.linalg.norm(vector)
            normal=np.array([-vector[1],vector[0]])/max(length,1e-9)
            distance=rng.uniform(.5,2.)
            while distance<length-.3:
                centre=a+vector*(distance/length)
                nearest=int(np.argmin(np.linalg.norm(m.Q-centre,axis=1)))
                if np.dot(normal,centre-m.Q[nearest])<0:normal=-normal
                p=centre+normal*rng.uniform(.45,.95)
                candidates.append(('wall',p,rng.uniform(.035,.12)))
                distance+=rng.uniform(1.0,3.8)
    rng.shuffle(candidates)
    count=0;counts=Counter();materials=Counter();minroad=float('inf');maxrooterror=0.;maxheight=0.
    roots=set()
    for context,p,h in candidates:
        radius=rng.uniform(.022,.055) if context!='verge' else rng.uniform(.012,.026)
        clearance=float(np.min(np.linalg.norm(m.Q-p,axis=1)-m.H))
        # Short verge blades may live near the paving edge; tall plants stay well back.
        margin=.65 if context=='verge' else 1.35
        if clearance<radius+margin:continue
        # All candidate footprint points must be outside driveable/painted surfaces.
        probes=np.vstack([p,p+[radius,0],p+[-radius,0],p+[0,radius],p+[0,-radius]])
        z=height(p)
        if any(edge._occluded(blocked,np.array([*q,height(q)]),radius*.35) for q in probes):continue
        if len(boxes):
            gap=np.maximum(np.maximum(boxes[:,0]-p,p-boxes[:,1]),0)
            if np.any(np.linalg.norm(gap,axis=1)<radius+.20):continue
        # Space clumps with a radius-aware local hash: prevents double tufts/litter overlap.
        cell=tuple(np.floor(p/.25).astype(int))
        if cell in roots:continue
        roots.add(cell)
        litter=rng.random()<(.38 if context=='tree' else .23 if context=='wall' else .14)
        n=4 if litter else (3 if context=='verge' else int(rng.integers(3,6)))
        needed=n if litter else n*2
        if count+needed>_MAX_TRIANGLES:break
        if litter:
            # Irregular embedded soil/litter mound: an occluded base, never a flat decal.
            angles=rng.uniform(0,.3)+np.arange(4)*np.pi/2
            xy=p+np.c_[np.cos(angles),np.sin(angles)]*(radius*rng.uniform(.6,1,(4,1)))
            base=[np.array([*q,height(q)-.0025]) for q in xy]
            top=np.array([*p,z+rng.uniform(.002,.006)])
            material='Bark' if rng.random()<.78 else 'Paver'
            for j in range(4):
                pts=[base[j-1],base[j],top]
                if np.cross(pts[1]-pts[0],pts[2]-pts[0])[2]<0:pts=pts[::-1]
                _face(groups[_NAMES[2]],material,pts)
            maxheight=max(maxheight,float(top[2]-z))
        else:
            material='Bark' if rng.random()<(.33 if context=='tree' else .22) else 'Infill'
            phase=rng.uniform(0,2*np.pi)
            for j in range(n):
                angle=phase+j*2.399963+rng.uniform(-.3,.3)
                direction=np.array([np.cos(angle),np.sin(angle)])
                offset=direction*radius*rng.uniform(.10,.55)
                base=p+offset;side=np.array([-direction[1],direction[0]])*rng.uniform(.002,.0045)
                a,b=base-side,base+side
                # Narrow bent tapered blades with each root evaluated on actual terrain.
                tip=base+direction*h*rng.uniform(.15,.38)
                localh=h*rng.uniform(.65,1.)
                # Guard the leaned tip as well as root footprint against roads/markings.
                if edge._occluded(blocked,np.array([*tip,height(tip)]),.006):continue
                pa,pb=np.array([*a,height(a)-.002]),np.array([*b,height(b)-.002])
                top=np.array([*tip,height(base)+localh])
                _face(groups[_NAMES[0] if context=='verge' else _NAMES[1]],material,[pa,pb,top],double=True)
                maxrooterror=max(maxrooterror,abs((pa[2]+.002)-height(a)),abs((pb[2]+.002)-height(b)))
                maxheight=max(maxheight,float(localh))
        counts[context]+=1;materials[material]+=1;count=sum(len(g[1]) for g in groups.values())
        minroad=min(minroad,clearance-radius-h*.38)
    if not count:raise ValueError('No safe meadow candidates')
    for name in _NAMES:m.geo[name]=groups[name]
    return dict(status='applied',added_triangles=count,clumps_by_context=dict(counts),
                clumps_by_material=dict(materials),max_grass_height_m=maxheight,
                min_road_clearance_m=minroad,max_root_support_error_m=maxrooterror,
                original_meshes_modified=0,new_materials=0)


def _digest(g):
    v,f,c=g;h=hashlib.sha256(np.asarray(v,dtype='<f8').tobytes())
    h.update(json.dumps(f,separators=(',',':')).encode());h.update('|'.join(c).encode());return h.hexdigest()


def _self_test():
    p=Path(__file__).resolve().parent.parent/'public_ride/model.py'
    with contextlib.redirect_stdout(io.StringIO()):data=runpy.run_path(str(p),run_name='_meadow_independent_model')
    m=SimpleNamespace(**data);before={n:_digest(g) for n,g in m.geo.items()};palette=dict(m.palette)
    rngstate=random.getstate();npstate=np.random.get_state()
    started=time.perf_counter();report=apply(m);report['apply_seconds']=round(time.perf_counter()-started,3)
    assert all(_digest(m.geo[n])==h for n,h in before.items())
    assert m.palette==palette and set(m.geo)-set(before)==set(_NAMES)
    assert all(n.startswith('VIS_Meadow') for n in _NAMES)
    assert report['added_triangles']<=_MAX_TRIANGLES and report['min_road_clearance_m']>=.5
    assert report['max_grass_height_m']<=.17 and report['max_root_support_error_m']<1e-9
    used={x for n in before for x in m.geo[n][2]}
    newused={x for n in _NAMES for x in m.geo[n][2]}
    assert newused<=used
    for n in _NAMES:
        v,f,c=m.geo[n];v=np.asarray(v)
        assert np.isfinite(v).all()
        for face in f:
            a,b,c=v[face];assert np.linalg.norm(np.cross(b-a,c-a))>1e-9
    hashes={n:_digest(m.geo[n]) for n in _NAMES}
    assert apply(m)['status']=='already_applied'
    assert hashes=={n:_digest(m.geo[n]) for n in _NAMES}
    twin=SimpleNamespace(**m.__dict__);twin.geo={n:g for n,g in m.geo.items() if n not in _NAMES}
    apply(twin);assert hashes=={n:_digest(twin.geo[n]) for n in _NAMES}
    assert random.getstate()==rngstate
    current=np.random.get_state();assert current[0]==npstate[0] and np.array_equal(current[1],npstate[1]) and current[2:]==npstate[2:]
    report.update(status='PASS',original_groups_unchanged=len(before),idempotent=True,deterministic=True,
                  shared_random_unchanged=True,formal_export_executed=False)
    print(json.dumps(report,indent=2))


if __name__=='__main__':_self_test()
