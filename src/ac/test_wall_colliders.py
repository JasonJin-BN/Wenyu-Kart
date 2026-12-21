"""Read-only wall tests: no exporter import and no KN5/report files written."""
import ast
import importlib.util
import math
import re
import struct
import sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=(HERE/'export.py').read_text()
TREE=ast.parse(SOURCE)
NAMES={'quads','collision_name','physical_mesh_name','closed_shell','tyre_outline',
       'tyre_collision_shells','register_collision_proxies','mesh','surface_frames','st'}
CONSTANTS={'COLLISION_MATERIAL','SURFACE_KEYS','SURFACE_ALIASES','TYRE_HALF_WIDTH',
           'TYRE_BOTTOM','TYRE_TOP','physical_name_map','wall_name_map','ASPHALT_PERIOD_METRES','KERB_COATINGS'}
nodes=[n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name in NAMES
       or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in CONSTANTS for t in n.targets)]
env=dict(np=np,math=math,re=re,struct=struct,P=lambda f,*v:struct.pack('<'+f,*v))
# Imported production UV constant, without importing/executing export.py.
import kerb_detail
env['KERB_PERIOD_METRES']=kerb_detail.PERIOD_METRES
exec(compile(ast.Module(body=nodes,type_ignores=[]),'export-read-only-functions','exec'),env)
sys.path[:0]=[str(HERE),str(HERE.parent/'public_ride')]
import model as m
env['m']=m
# Execute the unmodified source classification, excluding all top-level I/O.
start=next(i for i,n in enumerate(TREE.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='kind' for t in n.targets))
end=next(i for i,n in enumerate(TREE.body) if isinstance(n,ast.FunctionDef) and n.name=='quads')
env['defaultdict']=defaultdict
exec(compile(ast.Module(body=TREE.body[start:end],type_ignores=[]),'classification-only','exec'),env)
env['collision_proxy_names']=set()
proxies=env['tyre_collision_shells'](m)
env['register_collision_proxies'](proxies)
assert len(proxies)<len(m.wallpaths),'matching endpoint runs were not joined'

def canon(triangles):
 t=np.round(triangles,9);idx=np.lexsort((t[:,:,2],t[:,:,1],t[:,:,0]),axis=1)
 return np.ascontiguousarray(np.take_along_axis(t,idx[:,:,None],axis=1)).reshape(-1,9).view('V72').ravel()

def ray_hits(origin,direction,triangles):
 e1=triangles[:,1]-triangles[:,0];e2=triangles[:,2]-triangles[:,0]
 h=np.cross(direction,e2);det=np.einsum('ij,ij->i',e1,h)
 valid=abs(det)>1e-10;inv=np.zeros(len(det));inv[valid]=1/det[valid]
 s=origin-triangles[:,0];u=inv*np.einsum('ij,ij->i',s,h)
 q=np.cross(s,e1);v=inv*(q@direction);t=inv*np.einsum('ij,ij->i',e2,q)
 return t[valid&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)&(t>=0)]

all_triangles=np.concatenate(list(proxies.values()))
for name,t in proxies.items():
 assert t.shape[1:]==(3,3) and np.isfinite(t).all()
 assert np.all(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1e-9)
 assert np.allclose(t[:,:,2].min(),env['TYRE_BOTTOM']) and np.allclose(t[:,:,2].max(),env['TYRE_TOP'])
 # Exactly one triangle per winding; a single shell is closed and manifold.
 count=np.unique(canon(t),return_counts=True)[1];assert np.all(count==2),(name,'duplicate surfaces',count)
 single=t[:len(t)//2];edges=defaultdict(list)
 for tr in single:
  for a,b in zip(tr,np.roll(tr,-1,axis=0)):
   x,y=tuple(np.round(a,9)),tuple(np.round(b,9));edges[tuple(sorted((x,y)))].append((x,y))
 assert all(len(e)==2 and e[0]==e[1][::-1] for e in edges.values()),(name,'shell seam')
 # All samples at centres of face vertices/edges have a reverse winding.
 assert np.array_equal(t[len(t)//2:],single[:,[0,2,1]])

# Every stack: side crossings in both directions at wheel/body/top heights.
# Avoid exact cap/triangle diagonal degeneracy by a small origin offset.
checks=0
segments=[(a,b) for path in m.wallpaths for a,b in zip(m.xy(path),m.xy(path)[1:])]
for stack in m.stacks:
 p=np.asarray(stack[:2],float)
 a,b=min(segments,key=lambda ab: np.linalg.norm(p-(ab[0]+np.clip((p-ab[0])@(ab[1]-ab[0])/np.sum((ab[1]-ab[0])**2),0,1)*(ab[1]-ab[0]))))
 d=b-a;d/=np.linalg.norm(d);normal=np.array([-d[1],d[0],0.])
 for z in (-.12,.08,.30,.50):
  q=np.r_[p,z]
  for sign in (-1,1):
   hits=ray_hits(q+sign*normal, -sign*normal,all_triangles)
   assert len(hits) and hits.min()<1.,('uncovered stack',stack,z,sign)
   checks+=1
# All joins and original run endpoints intersect vertical caps/sides.
for path in m.wallpaths:
 p=m.xy(path)
 for i,q in enumerate(p):
  tangent=(p[min(i+1,len(p)-1)]-p[max(0,i-1)]);tangent/=np.linalg.norm(tangent)
  normal=np.r_[-tangent[1],tangent[0],0.]
  assert len(ray_hits(np.r_[q,.2]+normal,-normal,all_triangles)),('open endpoint/join',q)
# Rounded open ends do not grow into gates beyond surveyed path endpoints.
endpoints=[q for path in m.wallpaths for q in m.xy(path)[[0,-1]]]
for path in m.wallpaths:
 p=m.xy(path)
 for index,other in [(0,1),(-1,-2)]:
  q=p[index]
  if sum(np.linalg.norm(q-e)<1e-7 for e in endpoints)>1:continue
  outward=q-p[other];outward/=np.linalg.norm(outward)
  middle=(q+p[other])*.5
  owned=[t for t in proxies.values() if len(ray_hits(np.r_[middle,.2],np.array([0.,0.,1.]),t))]
  assert len(owned)==1,('ambiguous run owner',q,len(owned))
  hits=ray_hits(np.r_[q+outward*1e-4,.2],np.r_[outward,0.],owned[0])
  assert not len(hits) or hits.min()>.30,('cap extends into gate',q,hits.min())
# Added stacks off the surveyed domain are handled; duplicate on-path stacks
# must not create another proxy.
from types import SimpleNamespace
isolated=SimpleNamespace(wallpaths=[[(0,0),(2,0)]],xy=lambda p:np.asarray(p,float),stacks=[(1.,0.,'red',0),(5.,5.,'red',1)])
assert len(env['tyre_collision_shells'](isolated))==2

# Exact serialized mesh record: active=1, visible=1, renderable=0,
# no shadows, opaque. Includes non-proxy renderable regression checks.
env['materials']={'Collision':0,'Inner':1};env['report']={};env['FOLIAGE']=set();env['GROUND']=set()
for source_name,material in [(n+'_Collision_00','Collision') for n in proxies]+[('1WALL_Pit_blocks_Concrete_00','Inner'),('VIS_Tyres_Inner_00','Inner')]:
 t=next(iter(proxies.values()))[:2].copy();t=t[:,:,[0,2,1]];t[:,:,2]*=-1
 n,uv,tan=env['surface_frames'](t,source_name,material)
 rows=np.concatenate([t,n,uv,tan],axis=2).reshape(-1,11).astype('<f4');idx=np.arange(len(rows),dtype='<u2')
 blob=env['mesh'](source_name,material,rows,idx)
 typ,length=struct.unpack_from('<ii',blob,0);name=blob[8:8+length].decode('ascii');pos=8+length
 children,active,shadow,visible,transparent,nv=struct.unpack_from('<i4Bi',blob,pos);pos+=12+nv*44
 ni=struct.unpack_from('<i',blob,pos)[0];pos+=4+ni*2
 renderable=blob[pos+32]
 proxy=material=='Collision'
 assert (typ,children,active,visible,transparent)==(2,0,1,1,0)
 assert bool(renderable)==(not proxy) and (not proxy or shadow==0)
 if name.startswith('1WALL_'):
  assert not any(k.casefold() in name.casefold() for k in env['SURFACE_KEYS'] if k!='WALL'),name
# Check ALL physical names, including material and chunk suffixes, against
# every OTHER surface key. Also collect the old->new mappings for QA.
for (name,col),parts in env['groups'].items():
 if not name.startswith('1'):continue
 final=env['physical_mesh_name'](name+'_'+col+'_00')
 own=next(key for key in env['SURFACE_KEYS'] if final.startswith('1'+key+'_'))
 assert not any(key!=own and key.casefold() in final.casefold() for key in env['SURFACE_KEYS']),final
# Duplicate/invalid helper names are refused before any export.
try:env['register_collision_proxies']({'1WALL_invalid':np.zeros((1,3,3))})
except ValueError:pass
else:raise AssertionError('invalid provider geometry accepted')
provider=HERE/'solid_colliders.py'
if provider.exists():
 import solid_colliders
 extra=solid_colliders.build(m)
 assert not any(env['collision_name'](n).startswith('1WALL_stacks_') for n in extra)
 env['register_collision_proxies'](extra)
 assert solid_colliders.EXISTING_WALL_SOURCES<=env['wall']
 assert not set(solid_colliders.VISUAL_PROXY_SOURCES)&env['wall']
 # No exact duplicate collider surfaces with the old physical walls or the
 # tyre shells; provider surfaces are already double-sided, not doubled again.
 old=np.concatenate([np.concatenate(parts) for (name,col),parts in env['groups'].items() if name.startswith('1WALL_') and col!='Collision'])
 old_bytes=canon(old).tobytes();old_faces=set(old_bytes[i:i+72] for i in range(0,len(old_bytes),72))
 tyre_bytes=canon(all_triangles).tobytes();tyre_faces=set(tyre_bytes[i:i+72] for i in range(0,len(tyre_bytes),72))
 for label,t in extra.items():
  rows=canon(t);_,counts=np.unique(rows,return_counts=True);assert np.all(counts==2),label
  data=rows.tobytes();faces=set(data[i:i+72] for i in range(0,len(data),72))
  assert not faces&old_faces,(label,'duplicate old wall surface')
  assert not faces&tyre_faces,(label,'duplicate tyre surface')
 for (label,material),parts in env['groups'].items():
  if material!='Collision':continue
  actual=np.concatenate(parts);own=env['physical_mesh_name'](label+'_'+material+'_00')
  assert not any(k.casefold() in own.casefold() for k in env['SURFACE_KEYS'] if k!='WALL')
 # Serialize a representative triangle from EACH provider, parsing flags
 # directly from the exact production mesh() bytes (not a mocked record).
 for label,tri in extra.items():
  base=env['collision_name'](label);ac=tri[:1,:,[0,2,1]].copy();ac[:,:,2]*=-1
  ns,uv,tan=env['surface_frames'](ac,base,'Collision')
  v=np.concatenate([ac,ns,uv,tan],axis=2).reshape(-1,11)
  blob=env['mesh'](base+'_Collision_00','Collision',v,np.arange(3,dtype='<u2'))
  length=struct.unpack_from('<i',blob,4)[0];offset=8+length
  _,active,shadow,visible,alpha,nv=struct.unpack_from('<i4Bi',blob,offset)
  offset+=12+nv*44;ni=struct.unpack_from('<i',blob,offset)[0];offset+=4+ni*2
  assert (active,visible,shadow,alpha,blob[offset+32])==(1,1,0,0,0),label
 print('Provider integration PASS:',len(extra),'meshes',sum(len(t) for t in extra.values()),'triangles')
else:
 print('Provider integration PENDING: solid_colliders.py not delivered; actual export fails rather than silently omitting it.')
print('Tyre shells:',len(proxies),'triangles:',len(all_triangles),'stack side-ray checks:',checks)
print('Closed/double-sided shells, joined endpoints, height coverage, flags, case-insensitive keys: PASS')
print('Physical old -> new name mappings:')
for old,new in sorted(env['physical_name_map'].items()):print(' ',old,'->',new)
# Verify the report schema without executing the write/export statements.
assert 'wall_proxy_replacements=wall_proxy_replacements' in SOURCE
replacement_node=next(n for n in TREE.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='wall_proxy_replacements' for t in n.targets))
exec(compile(ast.Module(body=[replacement_node],type_ignores=[]),'qa-report-mapping','exec'),env)
assert len(env['wall_proxy_replacements']['1WALL_Stacks_Inner_00'])==len(proxies)
print('Legacy tyre replacement map:',env['wall_proxy_replacements'])
print('READ-ONLY TEST PASS; no KN5 or report written.')

if '--full-memory' in sys.argv:
 from PIL import Image
 # Complete visual meshes and serialization exactly as export.py does.
 # Existing collision groups are retained from the earlier integration test.
 env['report']={};env['physical_name_map']={};env['wall_name_map']={}
 start=next(i for i,n in enumerate(TREE.body) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='col' and 'm.stacks' in ast.unparse(n))
 end=next(i for i,n in enumerate(TREE.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='wall_proxy_replacements' for t in n.targets))
 # The actual source includes definitions of mesh/surface_frames here.
 # Material memberships are needed by those routines.
 consts=[n for n in TREE.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'ALBEDO','FOLIAGE','GROUND','TYRES'} for t in n.targets)]
 exec(compile(ast.Module(body=consts,type_ignores=[]),'material-memberships','exec'),env)
 exec(compile(ast.Module(body=TREE.body[start:end+1],type_ignores=[]),'complete-mesh-memory-only','exec'),env)
 assert len(env['wall_proxy_replacements']['1WALL_Stacks_Inner_00'])==len(proxies)
 texture_defs=[n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name in {'texture','dds','mat','periodic_noise'}]
 env['Image']=Image;env['HERE']=HERE
 exec(compile(ast.Module(body=texture_defs,type_ignores=[]),'materials-only','exec'),env)
 assert len(env['texture']('Collision'))==212
 assert env['mat']('Collision')
 print('FULL MEMORY SERIALIZATION PASS:',len(env['chunks']),'meshes;',sum(r[1] for r in env['report'].values()),'triangles')
 print('Full-memory legacy tyre replacement map:',env['wall_proxy_replacements'])
 print('NO KN5, REPORT OR TEXTURE FILES WRITTEN.')
