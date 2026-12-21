"""Wenyu public baseline -> static KN5. Coordinates: metres (x,z,-y)."""
import sys,struct,io,math,json,re,argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT/'content/tracks/wenyu_kart',
                    help='target track directory (default: content/tracks/wenyu_kart)')
OUT=parser.parse_args().output.resolve()
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'public_ride'))
import model as m
# Geometry modules own VIS-only changes; apply each exactly once, BEFORE
# marker/group extraction. Missing modules stop export, never a partial build.
from edge_detail import apply as apply_edge_detail
from marking_detail import apply as apply_marking_detail
apply_edge_detail(m)
apply_marking_detail(m)
# Preserve requested ecology/background order; both providers append VIS only.
from meadow import apply as apply_meadow
from horizon import apply as apply_horizon
apply_meadow(m)
apply_horizon(m)
import woodland
from kerb_detail import PERIOD_METRES as KERB_PERIOD_METRES
P=lambda fmt,*v:struct.pack('<'+fmt,*v)
def st(s):
 b=s.encode('ascii');return P('i',len(b))+b

# Albedo is display-referred sRGB, not linear light. Preserve midtones while
# leaving headroom for sunlit paint; no exposure/global gamma compensation.
ALBEDO={
 'Asphalt':(44,46,49),'Pit':(52,55,56),'Concrete':(105,104,98),
 'Apron':(91,94,91),'Paver':(99,100,93),'Grass':(34,70,42),
 'Infill':(40,70,43),'Pine':(35,62,44),'Fern':(42,72,45),
 'Leaf':(46,78,48),'Olive':(54,75,43),'Lime':(59,85,48),
 'TyreRed':(153,65,58),'TyreIvory':(189,185,173),'Inner':(47,45,43),
 'Rubber':(43,44,45),'RubberA':(49,49,51),'RubberB':(46,47,48),
 'KerbRed':(119,42,35),'KerbWhite':(132,128,119),
 'ScuffRed':(101,39,33),'ScuffWhite':(114,111,104),
 'Paint':(203,200,189),'White':(209,206,194),'Roof':(193,195,189),
 'Lamp':(192,201,203),'LED':(202,210,207),'Glow':(63,176,115),
}
FOLIAGE={'Pine','Fern','Leaf','Olive','Lime'}
GROUND={'Asphalt','Pit','Concrete','Apron','Paver','Grass','Infill',
        'KerbRed','KerbWhite','ScuffRed','ScuffWhite','Paint'}
TYRES={'TyreRed','TyreIvory','Rubber','RubberA','RubberB','Inner'}
# Daylight headroom is material-local, not a Pure/exposure adjustment.
# Ambient remains .48 for shaded/night legibility; markings/lights stay intact.
DIFFUSE_LEVELS={'Asphalt':.46,'Pit':.48,'Grass':.45,'Infill':.45,
                'Concrete':.50,'Apron':.50,'Paver':.50,
                **{key:.50 for key in FOLIAGE}}
# Old kerb paint must stay distinct from the bright lane-line Paint/White.
KERB_COATINGS={'KerbRed','KerbWhite','ScuffRed','ScuffWhite'}
KERB_SURFACES=KERB_COATINGS|{'Paver','Concrete'}
DIFFUSE_LEVELS.update(KerbRed=.46,KerbWhite=.42,ScuffRed=.43,ScuffWhite=.40,
                      Paver=.44,Concrete=.44)
STABLE_ALBEDO_MIPS=set(DIFFUSE_LEVELS)
# Approved 0.3.3 KN5 ABI: never prune unused legacy entries or re-sort
# new entries into this prefix. Old material IDs and DDS table positions stay
# stable when replacing a whole visual family (for example Lime/Pine trees).
LEGACY_MATERIAL_KEYS=(
 'Apron','Asphalt','Bark','Black','Canvas','Collision','Concrete','Dark','Display',
 'Faded','Fern','Glass','Glow','Grass','Infill','Inner','KerbRed','KerbWhite',
 'Lamp','Leaf','Lemon','Lime','Mist','Olive','Orange','Paint','Paver','Pine','Pit',
 'Red','Roof','Rubber','ScuffRed','ScuffWhite','Shade','Slate','Steel','Sunflower',
 'TyreIvory','TyreRed','White','Window','Yellow')
ASPHALT_PERIOD_METRES=23.08
ASPHALT_SIZE=4096
ASPHALT_NORMAL_KEY='Asphalt_normal'
_asphalt_images=None

def asphalt_images():
 # Build this matched pair once per export, not independently for each map.
 global _asphalt_images
 if _asphalt_images is None:
  from asphalt import build as build_asphalt
  pair=build_asphalt()
  if not isinstance(pair,(tuple,list)) or len(pair)!=2:
   raise ValueError('asphalt.build() must return (albedo, normal)')
  for image in pair:
   if not isinstance(image,Image.Image) or image.mode!='RGB' or image.size!=(ASPHALT_SIZE,ASPHALT_SIZE):
    raise ValueError('Asphalt maps must be matched 4096-square PIL RGB images')
  # Module RGB is +U/right, +V/image-down, +outward. Native-style decoding
  # is (2R-1, 1-2G, 2B-1) with B=cross(N,T), equivalent to retaining
  # image-down RGB with B=cross(T,N). No second green-channel inversion.
  # AcTools reference: Shaders/Includes/DarkMaterial.Base.fx and .Unpack.fx.
  _asphalt_images=tuple(pair)
 return _asphalt_images

def periodic_noise(rng,size,cells):
 # Smooth periodic lattice, sampled at texel centres. Wrap is part of the
 # interpolation itself, so all octaves remain continuous at the tile seam.
 src=rng.normal(size=(cells,cells)).astype('f')
 q=(np.arange(size,dtype='f')+.5)*cells/size
 i=np.floor(q).astype(int);t=q-i;t=t*t*(3-2*t)
 lo=src[i[:,None]%cells,i[None,:]%cells]*(1-t)[None,:]+src[i[:,None]%cells,(i[None,:]+1)%cells]*t[None,:]
 hi=src[(i[:,None]+1)%cells,i[None,:]%cells]*(1-t)[None,:]+src[(i[:,None]+1)%cells,(i[None,:]+1)%cells]*t[None,:]
 return lo*(1-t)[:,None]+hi*t[:,None]

def texture(key):
 if key==woodland.LEAVES:return woodland.leaf_dds()
 if key==woodland.BARK:return dds(woodland.bark_texture().convert('RGBA'),stable_mips=True)
 if key=='Asphalt':return dds(asphalt_images()[0].convert('RGBA'),stable_mips=True)
 if key==ASPHALT_NORMAL_KEY:return normal_dds(asphalt_images()[1])
 if key==COLLISION_MATERIAL:return dds(Image.new('RGBA',(4,4),(48,48,48,255)))
 if key=='Display':return dds(Image.open(HERE/'standby.png').convert('RGBA'))
 if key in KERB_COATINGS:
  from kerb_detail import texture as kerb_texture
  return dds(kerb_texture(key).convert('RGBA'),stable_mips=True)
 if key in {'Paver','Infill'}:
  from edge_detail import texture as edge_texture
  return dds(edge_texture(key).convert('RGBA'),stable_mips=True)
 if key in {'Paint','Faded'}:
  from marking_detail import texture as marking_texture
  return dds(marking_texture(key).convert('RGBA'),stable_mips=True)
 if key=='Grass':
  # Grass stays with the approved turf owner. Edge infill is separate.
  from turf import texture as turf_texture
  return dds(turf_texture(key).convert('RGBA'),stable_mips=True)
 size=1024 if key=='Asphalt' else 512 if key in {'Grass','Pit'} else 256 if key in GROUND|FOLIAGE|TYRES else 64
 col=np.array(ALBEDO[key] if key in ALBEDO else list(bytes.fromhex(m.palette[key])),float)
 if key not in ALBEDO:
  # Muted safety colours remain recognisable; neutral metal stays neutral.
  lum=col@np.array([.2126,.7152,.0722]);col=lum+(col-lum)*.80
 rng=np.random.default_rng(55+sum(map(ord,key)))
 if key in {'Asphalt','Pit'}:amps=(.022,.030,.047,.070)
 elif key in {'Grass','Infill'}:amps=(.065,.080,.085,.065)
 elif key in FOLIAGE:amps=(.055,.095,.100,.055)
 elif key in TYRES:amps=(.025,.030,.038,.032)
 else:amps=(.022,.030,.035,.030)
 if key in KERB_SURFACES:amps=(.016,.024,.035,.042)
 coarse=periodic_noise(rng,size,4);medium=periodic_noise(rng,size,17)
 fine=periodic_noise(rng,size,max(23,size//5));micro=periodic_noise(rng,size,size)
 gain=1+sum(a*n for a,n in zip(amps,(coarse,medium,fine,micro)))
 if key in KERB_SURFACES:
  # Smooth highlight shoulder, not a clipped/flattened bright paint patch.
  gain=1+.14*np.tanh((gain-1)/.14)
 tint=np.array([1.8,.6,-1.4]) if key not in FOLIAGE|{'Grass','Infill'} else np.array([-.8,1.1,.4])
 if key in {'Asphalt','Pit','Concrete','Apron','Paver'}:tint=np.array([.35,.3,.2])
 rgb=col*gain[:,:,None]+medium[:,:,None]*tint
 if key in KERB_COATINGS:
  # Low-amplitude irregular pigment, fine mineral grain and sparse pores.
  # No stripe-shaped wear, overlays, directional dirt or skid marks.
  pigment=periodic_noise(rng,size,7)
  rgb+=pigment[:,:,None]*np.array([1.4,1.1,.8])+fine[:,:,None]*1.6
  rgb-=np.maximum(-micro-.9,0)[:,:,None]*2.2
 # Aggregate/pores are isotropic: no racing line, tyre marks or directional dirt.
 if key in {'Asphalt','Pit','Concrete','Apron','Paver'}:
  rgb+=np.clip(micro-1.0,0,1.6)[:,:,None]*4-np.clip(-micro-1.15,0,1.5)[:,:,None]*5
 return dds(Image.fromarray(np.clip(rgb,0,235).astype('uint8')).convert('RGBA'),stable_mips=key in STABLE_ALBEDO_MIPS)
def dds(im,stable_mips=False):
 size,h=im.size;levels=size.bit_length();data=bytearray(b'DDS '+P('7I',124,0x2100f,h,size,size*4,0,levels)+bytes(44)+P('8I',32,65,0,32,0xff0000,0xff00,0xff,0xff000000)+P('5I',0x401008,0,0,0,0));assert len(data)==128
 if stable_mips:
  # Repeated 8-bit BOX resizing rounds upward at every level. Keep float
  # averages between levels and quantize only the DDS payload, preserving
  # the base albedo mean rather than washing out distant grazing-angle mips.
  # Opt in ONLY for the square, power-of-two ground/vegetation albedos.
  if size!=h or size&(size-1):raise ValueError('Stable albedo mips require square power-of-two input')
  pixels=np.asarray(im.convert('RGBA'),dtype=np.float32)
  for j in range(levels):
   packed=np.clip(np.rint(pixels),0,255).astype('uint8')
   data+=packed[:,:,[2,1,0,3]].tobytes()
   if pixels.shape[0]>1:
    n=pixels.shape[0]//2;pixels=pixels.reshape(n,2,n,2,4).mean(axis=(1,3))
 else:
  for j in range(levels):
   data+=im.tobytes('raw','BGRA');k=max(1,im.width//2);im=im.resize((k,max(1,im.height//2)),Image.Resampling.BOX)
 return data

def normal_dds(im):
 # Standard uncompressed A8R8G8B8 DDS, no sRGB transform, alpha=255 on ALL
 # levels: ksPerPixelNM may sample normal alpha even with opaque blend mode.
 # Process short bands so a 4096 map never needs a full-size float RGB copy.
 size,h=im.size
 if im.mode!='RGB' or size!=h or size&(size-1):
  raise ValueError('Normal DDS requires square power-of-two RGB input')
 levels=size.bit_length()
 data=bytearray(b'DDS '+P('7I',124,0x2100f,h,size,size*4,0,levels)+bytes(44)+P('8I',32,65,0,32,0xff0000,0xff00,0xff,0xff000000)+P('5I',0x401008,0,0,0,0))
 pixels=np.asarray(im);encoded=True
 for level in range(levels):
  n=pixels.shape[0];down=np.empty((n//2,n//2,3),dtype=np.float32) if n>1 else None
  for start in range(0,n,128):
   vectors=pixels[start:start+128].astype(np.float32,copy=True)
   if encoded:vectors=vectors/127.5-1.
   length=np.linalg.norm(vectors,axis=2,keepdims=True)
   if not np.isfinite(vectors).all() or np.any(length<1e-8) or np.any(vectors[:,:,2]<=0):
    raise ValueError('Asphalt normal contains invalid or backwards vectors')
   vectors/=length
   packed=np.empty((*vectors.shape[:2],4),dtype=np.uint8)
   packed[:,:,:3]=np.clip(np.rint((vectors+1)*127.5),0,255).astype(np.uint8)
   packed[:,:,3]=255
   data+=packed[:,:,[2,1,0,3]].tobytes()
   if down is not None:
    rows=vectors.shape[0]//2
    down[start//2:start//2+rows]=vectors.reshape(rows,2,n//2,2,3).mean(axis=(1,3))
  pixels=down;encoded=False
 return data

def mat(k):
 # Keep ksPerPixel dynamic-light diffuse support, including headlights.
 # Ground reflection controls are explicit: low ksSpecular alone does not
 # specify CSP's separate sun/Fresnel/ambient-specular shader properties.
 spec,exponent=.045,18.
 if k=='Display':spec,exponent=.09,24.
 if k in GROUND:spec,exponent=.018,9.
 if k in FOLIAGE|{'Bark','Infill'}:spec,exponent=.012,7.
 if k in TYRES:spec,exponent=.025,12.
 if k in {'Steel','Glass','Window'}:spec,exponent=.18,35.
 if k in {'White','Paint','KerbWhite','TyreIvory','Roof','Lamp','LED','Glow'}:spec,exponent=.022,12.
 prop={'ksAmbient':.48,'ksDiffuse':.68,'ksSpecular':spec,'ksSpecularEXP':exponent,'ksEmissive':0.,'ksAlphaRef':0.}
 if k in DIFFUSE_LEVELS:prop['ksDiffuse']=DIFFUSE_LEVELS[k]
 if k in GROUND|FOLIAGE:
  # Dry matte ground/vegetation: disable both the ordinary specular lobe and
  # optional CSP reflection paths, including grazing-angle Fresnel. Keep
  # ambient and non-ground emissive materials unchanged; diffuse/albedo
  # headroom is set per material above, without touching global exposure.
  # Exponents stay positive even when their corresponding intensity is zero.
  prop.update(ksSpecular=0.,ksSpecularEXP=32.,sunSpecular=0.,sunSpecularEXP=32.,
              fresnelC=0.,fresnelEXP=5.,fresnelMaxLevel=0.,stAmbientSpec=0.)
 if k==COLLISION_MATERIAL:prop.update(ksAmbient=0.,ksDiffuse=0.,ksSpecular=0.,ksSpecularEXP=1.)
 if k in woodland.MATERIALS:
  prop.update(ksAmbient=.50 if k==woodland.LEAVES else .48,
              ksDiffuse=.52 if k==woodland.LEAVES else .58,
              ksSpecular=0.,ksSpecularEXP=24.,sunSpecular=0.,sunSpecularEXP=24.,
              fresnelC=0.,fresnelEXP=5.,fresnelMaxLevel=0.,stAmbientSpec=0.)
  if k==woodland.LEAVES:prop['ksAlphaRef']=woodland.ALPHA_REF
 shader='ksPerPixelAT' if k==woodland.LEAVES else 'ksPerPixelNM' if k=='Asphalt' else 'ksPerPixel'
 # Cutouts are opaque/depth-writing, not blended or transparent-sorted.
 data=st('WY_'+k)+st(shader)+P('BBii',0,k==woodland.LEAVES,0,len(prop))
 for key,v in prop.items():
  e={'Display':(.8,.8,.8),'Glow':(.04,.28,.10),'LED':(.16,.17,.16),'Lamp':(.10,.105,.11)}.get(k,(0,0,0)) if key=='ksEmissive' else (0,0,0)
  # KN5 property layout: ValueA scalar, ValueB float2, ValueC float3, ValueD float4.
  data+=st(key)+P('10f',v,0,0,*e,0,0,0,0)
 mappings=[('txDiffuse',0,k+'.dds')]
 if k=='Asphalt':mappings.append(('txNormal',1,ASPHALT_NORMAL_KEY+'.dds'))
 data+=P('i',len(mappings))
 for sampler,slot,image in mappings:data+=st(sampler)+P('i',slot)+st(image)
 return data

def base(name,mat,count=0):return P('i',1)+st(name)+P('iB',count,1)+np.array(mat,dtype='<f4').tobytes()
markers={}
def point(name,q,d,height):
 x,y=q;a,b=d/np.linalg.norm(d);markers[name]=[[-b,0,-a,0],[0,1,0,0],[a,0,-b,0],[x,height,-y,1]]
for i in range(8):
 point(f'AC_START_{i}',*m.grid[i],.28)
 point(f'AC_PIT_{i}',m.xy((547+11*i,506)),m.D[0],.24)
point('AC_HOTLAP_START_0',*m.grid[0],.28)
for i,k in enumerate([0,486,972]):
 for sign,side in [(1,'L'),(-1,'R')]:point(f'AC_TIME_{i}_{side}',m.Q[k]+sign*m.N[k]*(m.H[k]+1.15),m.D[k],.65)
# Main ground geometry is shared by graphics and collision. Cosmetic lines never collide.
# Reinforced paver infill shares CONCRETE contact with its frame; its Infill
# albedo stays grassy. The actual outer grass slope uses GRASS contact.
kind={'1ROAD_Main':'ROAD','1KERB_Exit':'KERB','1KERB_Apex':'KERB','Pavers':'CONCRETE','Grass_grid':'CONCRETE','Verge_grass':'GRASS','Verge':'CONCRETE','Apron_start':'CONCRETE','Paddock':'CONCRETE','Access':'CONCRETE','Links_optional':'CONCRETE','Pit_pad':'PIT','Pit_return':'PIT','1PIT_Lane':'PIT','Site':'GRASS'}
wall={'Pit_blocks','Island','Pit_guard','Pit_tyres','GantryPad','Garage','Pit_tent','Fence','Canopy','Signals','Lighting','Truss'}
# Replace giant grass primitive with smaller cells; no openings between road and terrain.
groups=defaultdict(list)
def add(name,col,t):groups[(name,col)].append(t)
for name,(vertices,faces,cols) in m.geo.items():
 # Retain source trees in m.geo for collision/keep-outs; replace VIS only.
 if name in {'Site','Planting','Trunks'}:continue
 verts=np.array(vertices);buckets=defaultdict(list)
 for f,col in zip(faces,cols):
  # Classify complete original faces BEFORE triangulating: splitting a quad
  # must not leave half of an overhead beam in the physical Canopy group.
  visual_only=name in {'Shed','ShedLights'} or (name=='Canopy' and np.all(verts[f,2]>2.5))
  for j in range(1,len(f)-1):buckets[(col,visual_only)].append((f[0],f[j],f[j+1]))
 for (col,visual_only),fs in buckets.items():
  t=verts[np.array(fs)];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);flat=np.abs(cross[:,2])>1e-9
  if visual_only:
   add('VIS_'+name,col,t)
   if name=='Shed':add('VIS_'+name,col,t[:,[0,2,1]])
  elif name in kind:
   if name in ('1ROAD_Main','1KERB_Apex','1KERB_Exit','Verge','Pavers','Grass_grid','Verge_grass'):
    flip=cross[:,2]<0;t[flip]=t[flip][:,[0,2,1]];top=flat
   else:top=cross[:,2]>1e-9
   if top.any():add('1'+kind[name]+'_'+name,col,t[top])
   if (~top).any():add('VIS_'+name,col,t[~top])
  elif name in wall:
   add('1WALL_'+name,col,t)
  else:
   # Detail providers already use explicit VIS_* names. Keep those names
   # once (and their no-shadow VIS_Edge policy), never VIS_VIS_* or 1*.
   add(name if name.startswith('VIS_') else 'VIS_'+name,col,t)
   if name in ['Shed','Weldmesh','Sign','Gantry','Lettering','Lenses','Visors','Tyre_facing','Entry_screen','Entry_arrow','Arrow']:add('VIS_'+name,col,t[:,[0,2,1]])

def quads(q):return np.asarray(q)[:,[0,1,2,0,2,3]].reshape(-1,3,3)
add('1GRASS_Infield','Grass',quads([[(x,y,-.13),(x+8,y,-.13),(x+8,y+8,-.13),(x,y+8,-.13)] for x in range(-392,392,8)for y in range(-328,344,8)]))
# Collision-only closed, smooth-sided shells. The visual tyre mesh is not
# promoted to collision: individual tyre grooves/rings must not catch wheels.
COLLISION_MATERIAL='Collision'
SURFACE_KEYS=('CONCRETE','GRASS','ROAD','KERB','PIT','WALL')
SURFACE_ALIASES={'PIT':'service','ROAD':'lane','GRASS':'turf','CONCRETE':'masonry','KERB':'curb','WALL':'barrier'}
TYRE_HALF_WIDTH=.312
TYRE_BOTTOM=-.35
TYRE_TOP=.53
physical_name_map={}
wall_name_map={}

def physical_mesh_name(name):
 """Only the leading KEY may match, even under case-insensitive substring lookup."""
 own=next((key for key in SURFACE_KEYS if name.startswith('1'+key+'_')),None)
 if own is None:return name
 prefix='1'+own+'_';suffix=name[len(prefix):]
 if own=='WALL':suffix=suffix.lower()
 for key in SURFACE_KEYS:
  if key!=own:suffix=re.sub(key,SURFACE_ALIASES[key],suffix,flags=re.IGNORECASE)
 clean=prefix+suffix
 if any(key!=own and key.casefold() in clean.casefold() for key in SURFACE_KEYS):
  raise ValueError('Ambiguous physical mesh name: '+clean)
 if clean!=name:
  physical_name_map[name]=clean
  if own=='WALL':wall_name_map[name]=clean
 return clean

def collision_name(name):
 if not isinstance(name,str) or not name.startswith('1WALL_'):
  raise ValueError('Collision proxy name must start with 1WALL_: '+str(name))
 name=physical_mesh_name(name)
 name.encode('ascii')
 if len(name)==6:raise ValueError('Empty collision proxy name')
 return name

def closed_shell(outline):
 """Extrude a simple XY outline, including caps; emit both windings once."""
 p=np.asarray(outline,dtype=float)
 p=p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>1e-9]]
 if np.linalg.norm(p[0]-p[-1])<1e-9:p=p[:-1]
 area=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
 if area<0:p=p[::-1]
 def cross2(a,b):return a[0]*b[1]-a[1]*b[0]
 # Ear clipping provides nonoverlapping caps even around concave run bends.
 remaining=list(range(len(p)));caps=[]
 while len(remaining)>3:
  for j,b in enumerate(remaining):
   a,c=remaining[j-1],remaining[(j+1)%len(remaining)]
   if cross2(p[b]-p[a],p[c]-p[b])<=1e-12:continue
   others=np.array([k for k in remaining if k not in (a,b,c)],int)
   q=p[others]
   ab=(p[b,0]-p[a,0])*(q[:,1]-p[a,1])-(p[b,1]-p[a,1])*(q[:,0]-p[a,0])
   bc=(p[c,0]-p[b,0])*(q[:,1]-p[b,1])-(p[c,1]-p[b,1])*(q[:,0]-p[b,0])
   ca=(p[a,0]-p[c,0])*(q[:,1]-p[c,1])-(p[a,1]-p[c,1])*(q[:,0]-p[c,0])
   if np.any((ab>=-1e-12)&(bc>=-1e-12)&(ca>=-1e-12)):continue
   caps.append((a,b,c));remaining.pop(j);break
  else:raise ValueError('Tyre shell outline is not a simple polygon')
 caps.append(tuple(remaining))
 low=np.c_[p,np.full(len(p),TYRE_BOTTOM)];high=np.c_[p,np.full(len(p),TYRE_TOP)]
 sides=quads([[low[i],low[(i+1)%len(p)],high[(i+1)%len(p)],high[i]] for i in range(len(p))])
 caps=np.asarray(caps)
 single=np.concatenate([sides,high[caps],low[caps][:,[0,2,1]]])
 return np.concatenate([single,single[:,[0,2,1]]])

def tyre_outline(points):
 """Continuous offset, round exterior joins/endcaps; no segment end walls."""
 p=np.asarray(points,float)
 p=p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>1e-8]]
 radius=TYRE_HALF_WIDTH
 if len(p)==1:
  a=np.arange(24)*2*np.pi/24
  return p[0]+radius*np.c_[np.cos(a),np.sin(a)]
 d=np.diff(p,axis=0);length=np.linalg.norm(d,axis=1);d/=length[:,None]
 # Rounded ends stop AT the surveyed endpoints, never across gate openings.
 # Move only the cap centres, not the connected interior path or the model.
 if len(p)==2:radius=min(radius,length[0]*.499)
 if min(length[0],length[-1])<radius:
  raise ValueError('Tyre run endpoint segment is shorter than its cap radius')
 p=p.copy();p[0]+=radius*d[0];p[-1]-=radius*d[-1]
 n=np.c_[-d[:,1],d[:,0]]
 def arc(center,a,delta):
  steps=max(1,int(math.ceil(abs(delta)/(np.pi/12))))
  t=np.linspace(a,a+delta,steps+1)
  return center+radius*np.c_[np.cos(t),np.sin(t)]
 def side(sign):
  out=[p[0]+sign*radius*n[0]]
  for i in range(1,len(p)-1):
   turn=math.atan2(np.cross(np.r_[d[i-1],0.],np.r_[d[i],0.])[2],d[i-1]@d[i])
   if sign*turn < -1e-8:
    a=math.atan2(sign*n[i-1,1],sign*n[i-1,0]);out.extend(arc(p[i],a,turn))
   else:
    bisector=sign*(n[i-1]+n[i]);den=bisector@(sign*n[i])
    if abs(den)<1e-8:raise ValueError('Tyre run contains a 180-degree reversal')
    out.append(p[i]+radius*bisector/den)
  out.append(p[-1]+sign*radius*n[-1]);return np.asarray(out)
 left,right=side(1),side(-1)
 end=arc(p[-1],math.atan2(n[-1,1],n[-1,0]),-np.pi)
 start=arc(p[0],math.atan2(-n[0,1],-n[0,0]),-np.pi)
 return np.concatenate([left,end[1:],right[-2::-1],start[1:-1]])

def tyre_collision_shells(model):
 # Merge only exactly matching endpoints; intentional gate/run gaps stay open.
 paths=[np.asarray(model.xy(p),float) for p in model.wallpaths]
 changed=True
 while changed:
  changed=False
  for i in range(len(paths)):
   for j in range(i+1,len(paths)):
    a,b=paths[i],paths[j];joined=None
    if np.linalg.norm(a[-1]-b[0])<1e-7:joined=np.concatenate([a,b[1:]])
    elif np.linalg.norm(a[-1]-b[-1])<1e-7:joined=np.concatenate([a,b[-2::-1]])
    elif np.linalg.norm(a[0]-b[-1])<1e-7:joined=np.concatenate([b,a[1:]])
    elif np.linalg.norm(a[0]-b[0])<1e-7:joined=np.concatenate([a[::-1],b[1:]])
    if joined is not None:
     paths[i]=joined;paths.pop(j);changed=True;break
   if changed:break
 # Stacks normally follow wallpaths exactly. Cover additional independent
 # stacks as well, without placing a second shell on any surveyed run.
 segments=[(a,b) for path in paths for a,b in zip(path,path[1:])]
 extra=[]
 for stack in model.stacks:
  q=np.asarray(stack[:2],float);covered=False
  for a,b in segments:
   ab=b-a;t=np.clip((q-a)@ab/(ab@ab),0.,1.)
   if np.linalg.norm(q-(a+t*ab))<1e-5:covered=True;break
  if not covered:extra.append(q)
 # Neighbouring extra stacks get a smooth connecting shell, not tyre grooves.
 while extra:
  chain=[extra.pop(0)];growing=True
  while growing:
   growing=False
   for i,q in enumerate(extra):
    if np.linalg.norm(q-chain[-1])<=.70:chain.append(extra.pop(i));growing=True;break
    if np.linalg.norm(q-chain[0])<=.70:chain.insert(0,extra.pop(i));growing=True;break
  paths.append(np.asarray(chain))
 return {f'1WALL_stacks_{i:02}':closed_shell(tyre_outline(path)) for i,path in enumerate(paths)}

def register_collision_proxies(proxies):
 if not isinstance(proxies,dict):raise TypeError('build(m) must return a dict')
 for original,triangles in proxies.items():
  name=collision_name(original)
  if name in collision_proxy_names or any(n==name for n,c in groups):
   raise ValueError('Duplicate collision proxy: '+name)
  t=np.asarray(triangles,dtype=float)
  if t.ndim!=3 or t.shape[1:]!=(3,3) or not len(t) or not np.isfinite(t).all():
   raise ValueError('Invalid collision triangles: '+name)
  if np.any(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)<=1e-9):
   raise ValueError('Degenerate collision triangle: '+name)
  collision_proxy_names.add(name);add(name,COLLISION_MATERIAL,t)

collision_proxy_names=set()
register_collision_proxies(tyre_collision_shells(m))
# Supplied by the geometry owner. Do not silently omit this dependency: a
# missing provider must stop the export before any KN5 is written.
from solid_colliders import build as build_solid_colliders
extra_colliders=build_solid_colliders(m)
if any(collision_name(n).startswith('1WALL_stacks_') for n in extra_colliders):
 raise ValueError('solid_colliders must not duplicate the tyre-wall domain')
register_collision_proxies(extra_colliders)
# Repeated 3-row stacks, annular upper opening. Smooth tyre normals handled below.
for col in sorted(set(b[2] for b in m.stacks)):
 xy=np.array([(x,y,0) for x,y,c,g in m.stacks if c==col]);sides=12;ang=np.arange(sides)*2*np.pi/sides;cs=np.stack([np.cos(ang),np.sin(ang)],1)
 profile=[(.282,0),(.326,.035),(.326,.172),(.29,.211),(.18,.212),(.18,.015)]
 for l in range(3):
  for a,b in zip(profile,profile[1:]):
   if a[0]==.18 and l!=2:continue
   def ring(pr):return np.c_[cs*pr[0],np.full(sides,l*.215+pr[1]-.129)]
   x,y=ring(a),ring(b);t=quads(np.stack([x,np.roll(x,-1,0),np.roll(y,-1,0),y],1));k='Inner' if a[0]==.18 else col
   for start in range(0,len(xy),100):add('VIS_Tyres',k,(t[None]+xy[start:start+100,None,None,:]).reshape(-1,3,3))
woodland_packets=woodland.build(m)
active_material_keys=set(k for _,k in groups)|{p['material'] for p in woodland_packets.values()}
keys=list(LEGACY_MATERIAL_KEYS)+sorted(active_material_keys-set(LEGACY_MATERIAL_KEYS))
materials={k:i for i,k in enumerate(keys)};chunks=[];report={}
def mesh(name,col,v,idx,lod=(0.,2000.),bounds=None,cast_shadow=None):
 pos=v[:,:3];center=(pos.min(0)+pos.max(0))/2;r=np.linalg.norm(pos-center,axis=1).max()+.02
 if bounds is not None:center,r=bounds
 # Active/visible and renderable are independent KN5 fields. Collision
 # proxies stay active AND visible to scene traversal, but never render/cast.
 name=physical_mesh_name(name)
 if name in report:raise ValueError('Duplicate serialized mesh name: '+name)
 proxy=col==COLLISION_MATERIAL and name.startswith('1WALL_')
 active=True;visible=True;renderable=not proxy
 shadow=not proxy and not name.startswith(('1ROAD','1GRASS','1PIT','1KERB','1CONCRETE','VIS_Grid','VIS_Edge','VIS_Finish'))
 if cast_shadow is not None:shadow=bool(cast_shadow)
 report[name]=[len(v),len(idx)//3,col]
 return P('i',2)+st(name)+P('i4Bi',0,active,shadow,visible,0,len(v))+v.astype('<f4').tobytes()+P('i',len(idx))+idx.astype('<u2').tobytes()+P('ii6fB',materials[col],0,*lod,*center,r,renderable)
def surface_frames(ps,name,col):
 """Shading only: never displace positions or change winding/collision."""
 cross=np.cross(ps[:,1]-ps[:,0],ps[:,2]-ps[:,0])
 face=cross/np.linalg.norm(cross,axis=1)[:,None]
 normals=np.repeat(face[:,None,:],3,axis=1)
 tyre=name=='VIS_Tyres' or name=='1WALL_Pit_tyres'
 smooth=tyre or (col in FOLIAGE and 'Plant' in name)
 components=None
 if smooth:
  # Weld by position inside THIS object/material, then join corner normals
  # only across shared edges below the crease threshold. Point contacts and
  # disconnected crowns cannot smooth into each other. Do this BEFORE chunks.
  _,weld=np.unique(np.round(ps.reshape(-1,3),6),axis=0,return_inverse=True)
  corners=np.arange(ps.size//3).reshape(-1,3)
  edges=np.concatenate([corners[:,[0,1]],corners[:,[1,2]],corners[:,[2,0]]])
  ids=weld[edges];reverse=ids[:,0]>ids[:,1]
  edges[reverse]=edges[reverse,::-1];ids.sort(axis=1)
  _,group,counts=np.unique(ids,axis=0,return_inverse=True,return_counts=True)
  order=np.argsort(group,kind='stable');offset=np.r_[0,np.cumsum(counts)]
  parent=np.arange(len(weld));cp=np.arange(weld.max()+1)
  def root(a,p):
   while p[a]!=a:p[a]=p[p[a]];a=p[a]
   return a
  def join(a,b,p):
   a,b=root(a,p),root(b,p)
   if a!=b:p[max(a,b)]=min(a,b)
  limit=math.cos(math.radians(65 if tyre else 85))
  for g in np.flatnonzero(counts>=2):
   es=order[offset[g]:offset[g+1]]
   # Non-manifold or coincident shells keep their hard boundaries.
   if len(es)!=2:continue
   a,b=edges[es];join(int(weld[a[0]]),int(weld[a[1]]),cp)
   if face[a[0]//3]@face[b[0]//3]>=limit:
    for x,y in zip(a,b):join(int(x),int(y),parent)
  labels=np.array([root(i,parent) for i in range(len(parent))])
  # Corner-angle weighting is invariant to an arbitrary quad triangulation.
  weight=np.empty(ps.shape[:2])
  for j in range(3):
   u=ps[:,(j+1)%3]-ps[:,j];v=ps[:,(j+2)%3]-ps[:,j]
   weight[:,j]=np.arctan2(np.linalg.norm(np.cross(u,v),axis=1),np.einsum('ij,ij->i',u,v))
  accum=np.zeros((len(parent),3));np.add.at(accum,labels,(normals*weight[:,:,None]).reshape(-1,3))
  normals=accum[labels].reshape(ps.shape);normals/=np.linalg.norm(normals,axis=2)[:,:,None]
  if tyre:
   # Component centres provide cylindrical UVs on each independent tyre;
   # a full turn repeats once, with the seam unwrapped by whole periods.
   for x,y in ids:join(int(x),int(y),cp)
   components=np.array([root(int(i),cp) for i in weld]).reshape(-1,3)
 scale={'Asphalt':ASPHALT_PERIOD_METRES,'Grass':6.8,'Concrete':2.9,'Pit':4.7}.get(col,1.85)
 if col in KERB_COATINGS:scale=KERB_PERIOD_METRES
 # ONE fixed world-space projection for each material/object, not per face.
 # In particular road/kerb/verge all use XZ even on their sloping triangles.
 axis=1 if col in GROUND or name.startswith(('1ROAD','1KERB','1GRASS','1CONCRETE','1PIT')) else int(np.argmax(np.sum(np.abs(cross),axis=0)))
 axes={0:(2,1),1:(0,2),2:(0,1)}[axis]
 uv=ps[:,:,axes]/scale
 tangent=np.zeros_like(normals);tangent[:,:,axes[0]]=1
 if tyre:
  lo=np.full((cp.size,3),np.inf);hi=np.full((cp.size,3),-np.inf)
  np.minimum.at(lo,components.ravel(),ps.reshape(-1,3));np.maximum.at(hi,components.ravel(),ps.reshape(-1,3))
  center=(lo[components]+hi[components])*.5;delta=ps-center
  angle=np.arctan2(delta[:,:,2],delta[:,:,0])/(2*np.pi)
  angle-=np.round(angle-angle[:,:1])
  uv=np.stack([angle,ps[:,:,1]/.215],axis=2)
  tangent=np.stack([-delta[:,:,2],np.zeros_like(angle),delta[:,:,0]],axis=2)
 if col=='Display':
  # Preserve the live panel's exact crop, orientation and texture contract.
  uv=np.stack([(-ps[:,:,2]-m.Y+4.18)/5.12,(4.19-ps[:,:,1])/.64],2).clip(0,1);tangent[:]=[0,0,-1]
 # Gram-Schmidt on the exported (possibly smoothed) normal, including tyres.
 tangent-=np.sum(tangent*normals,axis=2)[:,:,None]*normals
 bad=np.linalg.norm(tangent,axis=2)<1e-8
 if bad.any():
  backup=np.cross(normals[bad],[0,1,0]);vertical=np.linalg.norm(backup,axis=1)<1e-8
  backup[vertical]=np.cross(normals[bad][vertical],[0,0,1]);tangent[bad]=backup
 tangent/=np.linalg.norm(tangent,axis=2)[:,:,None]
 return normals,uv,tangent

for (name,col),arrays in groups.items():
 t=np.concatenate(arrays)[:,:,[0,2,1]];t[:,:,2]*=-1
 cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);t=t[np.linalg.norm(cross,axis=1)>1e-9]
 if not len(t):continue
 ns,uvs,tans=surface_frames(t,name,col)
 for start in range(0,len(t),20000):
  ps=t[start:start+20000]
  rows=np.concatenate([ps,ns[start:start+20000],uvs[start:start+20000],tans[start:start+20000]],2).reshape(-1,11).astype('<f4');rows[rows==0]=0
  _,ind,idx=np.unique(rows.view('V44').reshape(-1),return_index=True,return_inverse=True)
  chunks.append(mesh(f'{name}_{col}_{start//20000:02}',col,rows[ind],idx.ravel()))
# Woodland packets supply explicit per-corner UV/normal/tangent data. Never
# project the leaf atlas per triangle or recompute its bent-card normals.
for name,packet in woodland_packets.items():
 rows=packet['rows'].copy()
 for offset in (0,3,8):
  part=rows[:,offset:offset+3].copy()
  rows[:,offset:offset+3]=part[:,[0,2,1]]
  rows[:,offset+2]*=-1
 center,radius=packet['bounds'];center=np.asarray(center)[[0,2,1]].copy();center[2]*=-1
 for start in range(0,len(rows),60000):
  part=rows[start:start+60000].copy();part[part==0]=0
  _,ind,idx=np.unique(part.view('V44').reshape(-1),return_index=True,return_inverse=True)
  chunks.append(mesh(f'{name}_{start//60000:02}',packet['material'],part[ind],idx.ravel(),
                     lod=packet['lod'],bounds=(center,radius),cast_shadow=packet['shadow']))
woodland_report=dict(materials=['WY_'+woodland.BARK,'WY_'+woodland.LEAVES],
                     mesh_prefix='VIS_Woodland_',lod_ranges=woodland.LOD_RANGES,
                     packets=len(woodland_packets),wind=woodland.WIND,canopy_audit=woodland.build.last_audit,
                     atlas_origin='top-left; four cells; root at local (512,1000)',
                     originals_hidden_visual_only=['Planting','Trunks'])
# QA can resolve both renamed legacy meshes and the old one-piece tyre wall.
wall_proxy_replacements={'1WALL_Stacks_Inner_00':[name for name,(_,_,col) in report.items() if name.startswith('1WALL_stacks_') and col==COLLISION_MATERIAL]}
file=OUT/'wenyu_kart.kn5'
with file.open('wb') as f:
 # Preserve all 44 old texture-table entries, including the normal map at
 # slot 43; append new woodland DDS only after this frozen legacy prefix.
 texture_keys=list(LEGACY_MATERIAL_KEYS)+[ASPHALT_NORMAL_KEY]+[k for k in keys if k not in LEGACY_MATERIAL_KEYS]
 f.write(b'sc6969'+P('iii',6,0,len(texture_keys)))
 for k in texture_keys:
  tex=texture(k);f.write(P('i',1)+st(k+'.dds')+P('i',len(tex))+tex)
 _asphalt_images=None
 f.write(P('i',len(keys)))
 for k in keys:f.write(mat(k))
 f.write(base('Root',np.eye(4),len(markers)+len(chunks)))
 for k,x in markers.items():f.write(base(k,x))
 for chunk in chunks:f.write(chunk)
(OUT/'report.json').write_text(json.dumps(dict(markers=markers,meshes=report,physical_name_map=physical_name_map,wall_name_map=wall_name_map,wall_proxy_replacements=wall_proxy_replacements,woodland=woodland_report),indent=1));print(file,file.stat().st_size,len(chunks),len(markers),sum(t[1] for t in report.values()))
