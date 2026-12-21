"""0.4.2 additive distant scenery. apply(m) ONLY appends VIS_Horizon*.

SOURCE / EVIDENCE BOUNDARY
Engineering: public_ride/model.py Outer_road axis/13 m width, Site elevation,
Planting/Trunks/Distant meshes. work/reference_check.png is a MODEL preview,
not survey photography. Public park context (not a trackside survey):
https://www.beijing.gov.cn/renwen/zt/stbj/sp/tm/202305/t20230509_3091121.html
Road continuation follows the existing model, not an independently surveyed
road. New low-rise blocks, woodland, poles and transmission structures are
SCHEMATIC: positions/heights/spacing not measured. No named landmark, sign,
river or mountain is invented. Coordinates are Blender metres, Z up.

No existing mesh/palette/config/light/collision is changed. Existing material
names only. Keep ALL VIS_Horizon* outside collision/proxy mappings. Standard
exporter visual fallback suffices (it may prepend another VIS_ in KN5).
Run python -B work/ac/horizon.py for independent in-memory tests, no export.
"""
from __future__ import annotations
import math
import numpy as np
PREFIX='VIS_Horizon'
P=PREFIX+'_Schematic_'
GROUND=-.14  # 1 cm underlap beneath existing -0.13 m grass
MAX_TRIANGLES=12000


def _components(data):
    """Connected component AABBs; do not treat an entire forest as one box."""
    vertices,faces,_=data
    v=np.asarray(vertices,float)
    if not len(v):return []
    _,ids=np.unique(np.round(v,7),axis=0,return_inverse=True)
    parents=np.arange(ids.max()+1)
    def root(a):
        while parents[a]!=a:
            parents[a]=parents[parents[a]];a=parents[a]
        return a
    for f in faces:
        a=root(ids[f[0]])
        for vertex in f[1:]:
            b=root(ids[vertex])
            if a!=b:parents[b]=a
    groups={}
    for i,index in enumerate(ids):
        key=root(index)
        if key not in groups:groups[key]=[v[i].copy(),v[i].copy()]
        else:
            groups[key][0]=np.minimum(groups[key][0],v[i])
            groups[key][1]=np.maximum(groups[key][1],v[i])
    return list(groups.values())


def _distance(p,a,b):
    ab=b-a;t=np.clip(np.dot(p-a,ab)/np.dot(ab,ab),0,1)
    return float(np.linalg.norm(p-a-t*ab))


def _plan(m):
    rng=np.random.default_rng(42019);geo={}
    records=dict(buildings=[],trees=[],poles=[],wires=[])
    def face(label,mat,points):
        if mat not in m.palette:raise ValueError('Missing existing material '+mat)
        points=np.asarray(points,float)
        if label.startswith(('Road','GroundApron')):
            if np.cross(points[1]-points[0],points[2]-points[0])[2]<0:
                points=points[::-1]
        v,f,c=geo.setdefault(P+label,[[],[],[]]);start=len(v)
        v.extend(tuple(map(float,p)) for p in points)
        f.append(list(range(start,start+len(points))));c.append(mat)
    def rod(label,mat,a,b,r):
        a,b=np.asarray(a,float),np.asarray(b,float);u=b-a;u/=np.linalg.norm(u)
        v=np.cross(u,[0,0,1] if abs(u[2])<.9 else [1,0,0]);v*=r/np.linalg.norm(v)
        w=np.cross(u,v);ring=[v+w,v-w,-v-w,w-v]
        for i in range(4):face(label,mat,[a+ring[i-1],a+ring[i],b+ring[i],b+ring[i-1]])
    def box(label,mat,x,y,w,d,z,h):
        a=np.array([[x-w/2,y-d/2,z],[x+w/2,y-d/2,z],
                    [x+w/2,y+d/2,z],[x-w/2,y+d/2,z]])
        b=a+[0,0,h];face(label,mat,b)
        for i in range(4):face(label,mat,[a[i-1],a[i],b[i],b[i-1]])
    # Existing exporter grass covers [-392,392] x [-328,344]. Underlap its
    # outer 2 m by 1 cm: no coplanar faces, no moat, no raised horizon wall.
    inner=np.array([[-390,-326],[390,-326],[390,342],[-390,342]],float)
    outer=np.array([[-1600,-1600],[1600,-1600],[1600,1600],[-1600,1600]],float)
    for i in range(4):
        j=(i+1)%4
        face('GroundApron','Grass',[(*inner[i],GROUND),(*outer[i],GROUND),
                                   (*outer[j],GROUND),(*inner[j],GROUND)])
    # Derive long-road direction/endpoints from actual Pit-material vertices.
    v,f,c=m.geo['Outer_road'];v=np.asarray(v,float)
    ids=[i for ff,mat in zip(f,c) if mat=='Pit' for i in ff]
    footprint=np.unique(np.round(v[ids,:2],8),axis=0);center=footprint.mean(0)
    _,_,axes=np.linalg.svd(footprint-center,full_matrices=False);tangent=axes[0]
    if tangent[1]<0:tangent=-tangent
    normal=np.array([-tangent[1],tangent[0]]);along=(footprint-center)@tangent
    ends=[center+tangent*along.min(),center+tangent*along.max()]
    road_a=ends[0]-tangent*720;road_b=ends[1]+tangent*720
    records['road']=[road_a,road_b]
    for side,endpoint in enumerate(ends):
        direction=tangent*(-1 if side==0 else 1);far=endpoint+direction*720
        strip=np.array([endpoint-normal*6.5,far-normal*6.5,far+normal*6.5,endpoint+normal*6.5])
        if np.cross(np.r_[strip[1]-strip[0],0],np.r_[strip[2]-strip[0],0])[2]<0:strip=strip[::-1]
        face('RoadContinuation','Pit',[(*p,-.08) for p in strip])
        for sign in (-1,1):
            a,b=endpoint+normal*6.5*sign,far+normal*6.5*sign
            face('RoadShoulder','Bank',[(*a,-.08),(*b,-.08),
                 (*(b+normal*1.6*sign),GROUND),(*(a+normal*1.6*sign),GROUND)])
        for offset in np.arange(8,715,14):
            a=endpoint+direction*offset;b=a+direction*5
            face('RoadPaint','Faded',[(*(a-normal*.06),-.078),(*(b-normal*.06),-.078),
                                    (*(b+normal*.06),-.078),(*(a+normal*.06),-.078)])
        poles=[]
        for offset in (45,125,205,285,365,445,525,605,685):
            p=endpoint+direction*offset+normal*11;poles.append(p)
            rod('UtilityPoles','Steel',(*p,GROUND),(*p,7.36),.065)
            box('UtilityCrossarms','Steel',*p,1.5,.075,7.13,.1)
            records['poles'].append((p.copy(),7.36))
        for a,b in zip(poles,poles[1:]):
            for shift in (-.58,.58):
                points=np.array([[*((1-t)*a+t*b+np.array([shift,0])),7.23-4*.65*t*(1-t)]
                                 for t in np.linspace(0,1,7)])
                for p,q in zip(points,points[1:]):rod('UtilityWires','Black',p,q,.012)
                records['wires'].append(points)
    obstacles=[]
    for name in ('Garage','Distant','Planting','Trunks','Pit_tent'):
        if m.geo.get(name) is not None:obstacles.extend(_components(m.geo[name]))
    records['existing_obstacles']=list(obstacles)
    def free(p,r):
        if _distance(p,road_a,road_b)<r+17:return False
        if np.min(np.linalg.norm(m.Q-p,axis=1)-m.H)<r+90:return False
        return all(np.linalg.norm(np.maximum(np.maximum(lo[:2]-p,p-hi[:2]),0))>=r+2
                   for lo,hi in obstacles)
    for x in (-345.,-390.,-440.):
        if all(not (lo[0]-18<x<hi[0]+18 and hi[1]>-460 and lo[1]<460)
               for lo,hi in obstacles):power_x=x;break
    else:raise ValueError('No unoccupied illustrative transmission corridor')
    records['power_x']=power_x
    tower_ys=(-440.,-150.,140.,430.)
    for y in tower_ys:
        for sx in (-1,1):
            for sy in (-1,1):
                base=np.array([power_x+sx*2.9,y+sy*2.9,GROUND])
                top=np.array([power_x+sx*.65,y+sy*.65,32.])
                box('TowerFeet','Concrete',base[0],base[1],1.,1.,GROUND,.45)
                rod('TransmissionTowers','Steel',base+[0,0,.45],top,.075)
        for level in range(6):
            z0=level*5.25+.4;z1=(level+1)*5.25+.4
            r0=2.9-2.25*z0/32;r1=2.9-2.25*z1/32
            for angle in range(4):
                a=angle*math.pi/2;u=np.array([math.cos(a),math.sin(a)])
                v=np.array([-u[1],u[0]])
                for sign in (-1,1):
                    p=np.array([power_x,y])+r0*(u+sign*v)
                    q=np.array([power_x,y])+r1*(u-sign*v)
                    rod('TransmissionTowers','Steel',(*p,z0),(*q,z1),.04)
        for z,width in ((25.,5.8),(29.,4.7)):
            rod('TransmissionArms','Steel',(power_x-width,y,z),(power_x+width,y,z),.075)
            for sx in (-1,1):
                rod('TransmissionInsulators','Roof',(power_x+sx*width,y,z),
                    (power_x+sx*width,y,z-1.1),.07)
    for ya,yb in zip(tower_ys,tower_ys[1:]):
        for z,width in ((23.9,5.8),(27.9,4.7)):
            for sx in (-1,1):
                points=np.array([[power_x+sx*width,(1-t)*ya+t*yb,z-4*3.6*t*(1-t)]
                                 for t in np.linspace(0,1,13)])
                for p,q in zip(points,points[1:]):rod('TransmissionWires','Black',p,q,.021)
                records['wires'].append(points)
    # Unlabelled flat-roof blocks, deliberately not recognizable landmarks.
    for x,y,w,d,h in [(-480,-310,34,19,6.5),(-485,235,42,22,8.),
                       (-185,-465,38,18,5.2),(25,-480,49,22,6.),
                       (180,455,39,20,7.),(410,345,46,24,8.5),
                       (465,-110,32,18,5.6),(10,480,32,20,6.)]:
        p=np.array([x,y],float);radius=math.hypot(w,d)/2
        if abs(x-power_x)<radius+22 or not free(p,radius):continue
        box('LowRiseWalls','Mist',x,y,w,d,GROUND,h)
        box('LowRiseRoofs','Roof',x,y,w+.4,d+.4,GROUND+h,.18)
        for floor in range(max(1,int(h/3))):
            z=GROUND+1.1+floor*2.7
            for wx in np.arange(x-w/2+3,x+w/2-2,5):
                face('LowRiseWindows','Window',[(wx-1.1,y-d/2-.003,z),
                     (wx+1.1,y-d/2-.003,z),(wx+1.1,y-d/2-.003,z+1.25),(wx-1.1,y-d/2-.003,z+1.25)])
        lo=np.array([x-w/2-.3,y-d/2-.3,GROUND]);hi=np.array([x+w/2+.3,y+d/2+.3,GROUND+h+.18])
        obstacles.append((lo,hi));records['buildings'].append((lo,hi))
    # Broken woodland belts: no evenly spaced artificial wall of tree cards.
    for trial in range(300):
        side=trial%4;long=rng.uniform(-530,530);distance=rng.uniform(320,530)
        p=np.array([(long if side<2 else distance*(1 if side==2 else -1)),
                    (distance*(1 if side==0 else -1) if side<2 else long)])
        h=rng.uniform(6,12);radius=rng.uniform(2.2,3.8)
        if abs(p[0]-power_x)<radius+22 or not free(p,radius):continue
        if len(records['trees'])>=115:break
        rod('WoodlandTrunks','Bark',(*p,GROUND),(*p,GROUND+h*.53),.14)
        material=('Olive','Leaf','Fern')[len(records['trees'])%3];rings=[]
        for z,r in ((h*.35,radius*.45),(h*.64,radius),(h,radius*.2)):
            rings.append([(*tuple(p+np.array([math.cos(i*math.pi/3),math.sin(i*math.pi/3)])*r),GROUND+z)
                          for i in range(6)])
        for a,b in zip(rings,rings[1:]):
            for i in range(6):face('WoodlandCrowns',material,[a[i-1],a[i],b[i],b[i-1]])
        face('WoodlandCrowns',material,rings[-1])
        obstacles.append((np.r_[p-radius,GROUND],np.r_[p+radius,GROUND+h]))
        records['trees'].append((p.copy(),radius,h))
    return geo,records


def _validate(m,geo,records):
    triangles=0;min_clearance=float('inf')
    for name,(vertices,faces,materials) in geo.items():
        if not name.startswith(PREFIX):raise AssertionError('Non-visual name')
        v=np.asarray(vertices,float)
        if not np.isfinite(v).all() or len(faces)!=len(materials):raise AssertionError(name)
        if set(materials)-m.palette.keys():raise AssertionError('New material')
        for start in range(0,len(v),384):
            d=np.linalg.norm(v[start:start+384,:2,None]-m.Q.T[None,:,:],axis=1)-m.H
            min_clearance=min(min_clearance,float(d.min()))
        for f in faces:
            p=v[f]
            for i in range(1,len(p)-1):
                if np.linalg.norm(np.cross(p[i]-p[0],p[i+1]-p[0]))<1e-10:
                    raise AssertionError('Degenerate face '+name)
                if name.startswith((P+'Road',P+'GroundApron')):
                    if np.cross(p[i]-p[0],p[i+1]-p[0])[2]<=0:
                        raise AssertionError('Downward terrain/road triangle')
                triangles+=1
    if triangles>MAX_TRIANGLES:raise AssertionError('Distant polygon budget exceeded')
    if min_clearance<70:raise AssertionError('Distant scenery intrudes into track area')
    # Check every wire segment against existing and new buildings/crowns using
    # conservative slab intersection (not just sampled endpoints).
    boxes=list(records['existing_obstacles'])+records['buildings']
    boxes += [(np.r_[p-r,GROUND],np.r_[p+r,GROUND+h]) for p,r,h in records['trees']]
    def intersects(a,b,lo,hi):
        d=b-a;t0,t1=0.,1.
        for axis in range(3):
            if abs(d[axis])<1e-12:
                if a[axis]<lo[axis] or a[axis]>hi[axis]:return False
            else:
                u,v=(lo[axis]-a[axis])/d[axis],(hi[axis]-a[axis])/d[axis]
                t0=max(t0,min(u,v));t1=min(t1,max(u,v))
                if t0>t1:return False
        return True
    for points in records['wires']:
        if points[:,2].min()<6.4:raise AssertionError('Low wire')
        for a,b in zip(points,points[1:]):
            lo=np.minimum(a,b);hi=np.maximum(a,b)
            for blo,bhi in boxes:
                if np.any(bhi<lo) or np.any(blo>hi):continue
                if intersects(a,b,blo,bhi):raise AssertionError('Wire through building/crown')
    return dict(meshes=len(geo),triangles=triangles,trees=len(records['trees']),
                low_rise_blocks=len(records['buildings']),transmission_towers=4,
                track_edge_clearance_metres=min_clearance,
                illustrative='New scenery schematic; road follows existing model axis.')


def apply(m):
    """Append visual geometry atomically. Never overwrite/delete existing data."""
    existing=[name for name in m.geo if name.startswith(PREFIX)]
    if existing:return dict(applied=False,existing=tuple(existing))
    geo,records=_plan(m);report=_validate(m,geo,records)
    m.geo.update(geo)
    return dict(applied=True,**report)


def _self_test():
    import hashlib
    import pickle
    import runpy
    from pathlib import Path
    from types import SimpleNamespace
    path=Path(__file__).resolve().parent.parent/'public_ride/model.py'
    disk_before=hashlib.sha256(path.read_bytes()).hexdigest()
    m=SimpleNamespace(**runpy.run_path(str(path),run_name='horizon_readonly_model'))
    def digest(x):return hashlib.sha256(pickle.dumps(x,protocol=5)).hexdigest()
    before={n:digest(d) for n,d in m.geo.items()};palette=digest(m.palette)
    a,records=_plan(m);report=_validate(m,a,records)
    b,_=_plan(m)
    assert digest(a)==digest(b),'Non-deterministic scenery'
    assert not set(a)&set(m.geo),'Existing object overwrite'
    first=apply(m)
    assert first['applied'] and first['triangles']==report['triangles']
    assert digest({name:m.geo[name] for name in a})==digest(a)
    assert not apply(m)['applied']
    assert {n:digest(m.geo[n]) for n in before}==before,'Old geometry changed'
    assert digest(m.palette)==palette,'Palette changed'
    assert disk_before==hashlib.sha256(path.read_bytes()).hexdigest()
    assert 60<=report['trees']<=115
    assert report['low_rise_blocks']>=4
    for label in ('WoodlandTrunks','TowerFeet','LowRiseWalls','UtilityPoles'):
        v=np.asarray(a[P+label][0])
        assert abs(v[:,2].min()-GROUND)<.2,label
    # New road runs extend OUTSIDE old endpoints; the ground apron has a hole
    # for the existing site. No duplicate existing object is generated.
    vertices,faces,_=a[P+'GroundApron']
    for f in faces:
        points=np.asarray([vertices[i] for i in f])
        assert np.all(points[:,2]==GROUND)
    print('HORIZON_SELF_TEST_PASS',report)
    print('Existing geometry/palette unchanged; idempotent and deterministic; finite existing-material VIS meshes; budget/ground/wires/clearance verified.')
    print('SCHEMATIC: low-rise blocks, utility/HV route and woodland positions; no landmark or surveyed layout claim.')
    print('No file writes and no exporter imported/executed.')


if __name__=='__main__':_self_test()
