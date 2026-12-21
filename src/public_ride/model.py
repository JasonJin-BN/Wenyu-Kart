import numpy as np, math, os,random
from math import *
P=[(558,443),(487,443),(442,443),(427,441),(416,435),(409,425),(399,397),(383,344),(380,322),(382,301),(399,207),(407,169),(413,158),(424,150),(436,148),(448,151),(458,160),(463,172),(467,201),(472,213),(481,220),(493,222),(505,219),(522,207),(577,157),(594,144),(613,138),(650,138),(716,139),(735,140),(745,147),(750,159),(747,172),(739,180),(687,213),(624,254),(612,259),(602,259),(566,247),(554,245),(544,248),(499,276),(445,312),(436,321),(432,334),(435,349),(449,375),(463,388),(482,395),(515,396),(553,396),(572,393),(588,382),(595,369),(601,348),(612,330),(630,318),(648,314),(676,314),(705,309),(728,299),(750,281),(769,257),(784,227),(814,155),(821,143),(834,137),(847,139),(873,150),(881,160),(881,174),(867,236),(855,285),(846,300),(833,308),(781,326),(729,344),(714,352),(706,365),(704,381),(710,396),(722,406),(735,410),(747,408),(763,401),(775,402),(786,409),(790,422),(785,435),(773,442),(751,443),(670,443)]
def path(p):
 p=np.array(p,float);v=np.roll(p,-1,axis=0)-p;l=np.linalg.norm(v,axis=1);v/=l[:,None];t=v+np.roll(v,1,axis=0);t/=np.linalg.norm(t,axis=1)[:,None];q=[]
 for i,d in enumerate(l):
  u=np.arange(0,1,0.45/d)[:,None];j=(i+1)%len(p);q.extend(p[i]+(3*u*u-2*u**3)*(p[j]-p[i])+d*u*(1-u)*((1-u)*t[i]-u*t[j]))
 q=np.array(q+[p[0]]);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))];a=np.linspace(0,s[-1],1458,endpoint=False);return np.array([np.interp(a,s,x) for x in q.T]).T,s[-1]
q,L=path(P);k=1166/L;print('length pixels, scale, straight:',L,k,330*k,flush=True)
def xy(p):return (np.array(p)-[630,338])*[k,-k]
Q=xy(q);D=np.roll(Q,-1,0)-np.roll(Q,1,0);D/=np.linalg.norm(D,axis=1)[:,None];N=np.c_[-D[:,1],D[:,0]];bend=(N*(np.roll(D,-4,0)-np.roll(D,4,0))).sum(1)/6.4;print(max(abs(bend)),flush=True)
from collections import defaultdict
geo=defaultdict(lambda:[[],[],[]]);random.seed(18);r=random.random
palette=dict(Asphalt='383d43',White='f7f4e7',Red='e63729',Black='191f25',Grass='8d9d61',Apron='aaa99c',Pit='51585b',Steel='65737c',Roof='d7d9d4',Glass='264757',Yellow='f3b633',Bark='75563d',Pine='335a43',Leaf='547848',Lime='758d48',Shadow='57683e',Bank='bcb38c',Blue='15878d')
def face(name,m,points):
 v,f,c=geo[name];f.append(list(range(len(v),len(v)+len(points))));v.extend(points);c.append(m)
def prism(name,m,p,z,h):
 a=[(*u,z) for u in p];b=[(*u,z+h) for u in p];face(name,m,b);face(name,m,a[::-1]);
 for i in range(len(p)):face(name,m,[a[i-1],a[i],b[i],b[i-1]])
def rect(name,m,x,y,w,d,z,h,angle=0):
 a=np.array([cos(angle),sin(angle)])*w/2;b=np.array([-sin(angle),cos(angle)])*d/2;c=np.array([x,y]);prism(name,m,[c-a-b,c+a-b,c+a+b,c-a+b],z,h)
def box(name,m,x,y,w,d,z,h):rect(name,m,*xy((x,y)),w*k,d*k,z,h)
def line(name,m,p,w,h,z=0):
 for a,b in zip(xy(p),xy(p[1:])):
  u=b-a;rect(name,m,*((a+b)*.5),np.linalg.norm(u)+.02,w,z,h,atan2(u[1],u[0]))
def tape(name,m,a,b,z):
 v,f,c=geo[name];start=len(v);n=len(Q)
 for pt,norm,lft,rgt in zip(Q,N,np.broadcast_to(a,n),np.broadcast_to(b,n)):v.extend([(*(pt+lft*norm),z),(*(pt+rgt*norm),z)])
 for i in range(n):
  j=start+2*i;t=start+2*((i+1)%n);f.append([j,t,t+1,j+1]);c.append(m)
W=3.75
width=np.interp(np.arange(len(Q)),[0,62,90,113,1240,1270,1310,1350,1457],[9.4,9.4,8.35,7.5,7.5,7.75,8.6,9.4,9.4])
H=width*.5
palette.update(Grass='939255',Steel='96a0a4',Glow='2bff96',Bank='baa17b',Red='c53930',Rubber='202127',Asphalt='39393c',Paint='e3dfd3',KerbRed='c65d53',KerbWhite='ded4c4')

tape('1ROAD_Main','Asphalt',-H,H,0)
for side in [-1,1]:
 a=side*(H-.11);tape('Edge_lines','Paint',a-.052,a+.052,.002)
# Index intervals on the unwrapped imagery. Positive side = left.
sections={-1:[(67,94,.55),(139,159,.52),(236,285,.58),(332,368,1.74),(385,409,.55),(467,507,.57),(583,601,.51),(646,696,1.78),(835,883,.56),(1026,1048,.55),(1059,1089,.55),(1139,1165,.56),(1202,1225,1.62),(1294,1341,.63)],1:[(23,66,1.72),(198,237,1.73),(295,332,.55),(433,472,1.79),(507,529,1.68),(614,634,.5),(695,768,.56),(803,839,.54),(886,970,.55),(990,1027,1.72),(1079,1117,1.78),(1227,1291,.56),(1365,1422,1.69)]}
palette.update(KerbRed='bc4840',KerbWhite='ebe5d7',Concrete='bbb6a9',Faded='b8b8b0')
palette.update(KerbRed='b64540',KerbWhite='dbd6ca',ScuffRed='963f39',ScuffWhite='b5b1a7',Paver='a29c88',Infill='62773c',Joint='756d62')
# Working estimates: painted width and crest in metres. Not surveyed.
profiles={67:(.75,.045),139:(.70,.037),236:(.78,.044),295:(.72,.040),385:(.70,.035),467:(.76,.045),583:(.68,.033),614:(.68,.033),695:(.75,.041),803:(.72,.038),835:(.72,.038),886:(.73,.035),1026:(.70,.038),1059:(.72,.04),1139:(.70,.037),1227:(.75,.042),1294:(.8,.047)}
# One partitioned, open-top ribbon per side: no stacked verge or vertical
# paver skirt. The far grass edge meets the existing Site top at -0.13 m.
EDGE_GROUND_Z=-.13
EDGE_VERGE_WIDTH=.96
EDGE_PAVER_WIDTH=.72
EDGE_GRASS_WIDTH=1.20
EDGE_PROFILE_DATA={}

def edge_ease(t):
 t=np.clip(t,0.,1.)
 return t*t*t*(10.+t*(-15.+6.*t))

def edge_profile(u,broad):
 # Monotone cubic Hermite interpolation rounds the estimated section
 # without overshoot; horizontal tangents at both lateral joins.
 if broad not in EDGE_PROFILE_DATA:
  knots=np.array([(0,0),(.09,.12),(.25,.36),(.48,.69),(.78,1),(.94,.85),(1,.35)] if broad else [(0,0),(.08,.05),(.26,.35),(.49,.87),(.62,1),(1,.18)])
  x,y=knots.T;dx=np.diff(x);sec=np.diff(y)/dx;slopes=np.zeros(len(x))
  for j in range(1,len(x)-1):
   if sec[j-1]*sec[j]>0:
    a=2*dx[j]+dx[j-1];b=dx[j]+2*dx[j-1]
    slopes[j]=(a+b)/(a/sec[j-1]+b/sec[j])
  EDGE_PROFILE_DATA[broad]=(x,y,dx,slopes)
 x,y,dx,slopes=EDGE_PROFILE_DATA[broad]
 u=np.asarray(u);j=np.clip(np.searchsorted(x,u,side='right')-1,0,len(x)-2)
 t=(u-x[j])/dx[j]
 return (2*t**3-3*t*t+1)*y[j]+(t**3-2*t*t+t)*dx[j]*slopes[j]+(-2*t**3+3*t*t)*y[j+1]+(t**3-t*t)*dx[j]*slopes[j+1]

def edge_height(band,u,blend,crest,broad):
 end=crest*(.35 if broad else .18)
 if band==0:return (1-blend)*(-.048*edge_ease(u))+blend*crest*edge_profile(u,broad)
 if band==1:return (1-blend)*(-.048-.042*edge_ease(u))+blend*(end+(-.016-end)*edge_ease(u))
 start=(1-blend)*(-.09)+blend*(-.016)
 return start+(EDGE_GROUND_Z-start)*edge_ease(u)

from kerb_drainage import subdivide as drainage_subdivide
DRAINAGE_RUNS=[]
meta=[]
edge_rows={}
for side,runs in sections.items():
 # Every station has the same three bands, including at the start/end of a
 # painted run. Feather both width and height into the ordinary verge.
 rows=[dict(blend=0.,crest=0.,broad=False,width=EDGE_VERGE_WIDTH,run=None,dist=0.) for _ in Q]
 for lo,hi,old in runs:
  broad=old>1;w,h=profiles.get(lo,(round(old*1.14,2),.012))
  meta.append([lo,hi,side,w,round(h*1000)])
  feet=Q[lo:hi+1]+side*H[lo:hi+1,None]*N[lo:hi+1]
  along=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(feet,axis=0),axis=1))]
  # Use a 2.4 m feather, shortened only for runs under 4.8 m long.
  if broad:DRAINAGE_RUNS.append(dict(side=side,lo=lo,hi=hi,length=float(along[-1]),period=.300,max_depth=.002))
  feather=min(2.4,along[-1]/2)
  for j,i in enumerate(range(lo,hi+1)):
   t=float(edge_ease(min(along[j],along[-1]-along[j])/feather))
   ramp=(.08+.92*t) if broad else (.74+.26*t)
   rows[i]=dict(blend=t,crest=h,broad=broad,width=EDGE_VERGE_WIDTH+(w*ramp-EDGE_VERGE_WIDTH)*t,run=(lo,hi),dist=along[j])
 edge_rows[side]=rows
 # Include the crest locations in a fine common transverse grid.
 lateral=np.unique(np.r_[np.linspace(0,1,25),.08,.09,.25,.26,.48,.49,.62,.78,.91,.94])
 grass=np.linspace(0,1,13)
 paver_stations=np.unique(np.r_[np.arange(5)/4,[(cell+t)/4 for cell in range(4) for t in (.2,.8)]])
 point_cache={}
 def point(row_index,band,u):
  key=(row_index,band,float(u))
  if key not in point_cache:
   row=rows[row_index];offset=(row['width']*u if band==0 else row['width']+EDGE_PAVER_WIDTH*u if band==1 else row['width']+EDGE_PAVER_WIDTH+EDGE_GRASS_WIDTH*u)
   pos=Q[row_index]+side*N[row_index]*(H[row_index]+offset)
   point_cache[key]=np.array([*pos,edge_height(band,u,row['blend'],row['crest'],row['broad'])])
  return point_cache[key]
 for i in range(len(Q)):
  j=(i+1)%len(Q);rb=rows[j]
  run=next(((lo,hi,old) for lo,hi,old in runs if lo<=i<hi),None)
  broad=run is not None and run[2]>1
  shade='White' if int(rb['dist']/(1.68 if broad else .91))%2 else 'Red'
  name=('1KERB_Exit' if broad else '1KERB_Apex') if run else 'Verge'
  def strip(object_name,material,band,stations):
   for a,b in zip(stations,stations[1:]):
    face(object_name,material,[point(i,band,a),point(j,band,a),point(j,band,b),point(i,band,b)][::side])
  for a,b in zip(lateral,lateral[1:]):
   m=(('Scuff' if .09<=(a+b)/2<.26 or (.26<=(a+b)/2<.49 and j%7==0) else 'Kerb')+shade) if run else 'Concrete'
   if broad:
    lo,hi,_=run
    s0,s1=rows[i]['dist'],rows[j]['dist'];total=rows[hi]['dist']
    q=[point(i,0,a),point(j,0,a),point(j,0,b),point(i,0,b)]
    for triangle in drainage_subdivide(q,float(a),float(b),s0,s1,total,rows[i]['blend'],rows[j]['blend']):
     face(name,m,triangle[::side])
   else:strip(name,m,0,[a,b])
  if run:
   # Infill and pavers tessellate ONE surface. No raised decals, hidden
   # paver sheet, or collision-producing vertical outer wall.
   count=max(1,round(np.linalg.norm(point(j,1,0)-point(i,1,0))/.19))
   us=np.unique(np.r_[np.arange(count+1)/count,[(cell+t)/count for cell in range(count) for t in (.2,.8)]])
   vs=paver_stations
   grid_points=[[((1-u)*point(i,1,v)+u*point(j,1,v)) for v in vs] for u in us]
   for iu,(a,b) in enumerate(zip(us,us[1:])):
    for iv,(c,d) in enumerate(zip(vs,vs[1:])):
     infill=.2<((a+b)*.5*count)%1<.8 and .2<((c+d)*2)%1<.8
     face('Grass_grid' if infill else 'Pavers','Infill' if infill else 'Paver',[grid_points[iu][iv],grid_points[iu+1][iv],grid_points[iu+1][iv+1],grid_points[iu][iv+1]][::side])
  else:strip('Verge_grass','Grass',1,paver_stations)
  strip('Verge_grass','Grass',2,grass)
 del point_cache
for ofs in [-3.61,-2.02,2.02,3.61]:
 for i in range(1308,1350):
  face('Grid_return','Faded',[(*(Q[j]+N[j]*(ofs+a)),.007) for j,a in [(i,-.05),(i+1,-.05),(i+1,.05),(i,.05)]])
# Landscape and service roads
box('Site','Grass',630,320,1700,1450,-.48,.35)
prism('Paddock','Apron',xy([(403,475),(688,475),(705,528),(672,582),(439,582)])[::-1],-.12,.06)
line('Access','Apron',[(331,530),(389,566),(459,585),(665,585),(708,546),(821,460),(900,305),(928,164),(900,103),(391,100),(353,188),(322,423),(331,530)],8,.035,-.12)
line('Outer_road','Pit',[(560,937),(1184,-156)],13,.04,-.12)
for i in range(-15,41):line('Outer_road','White',[(728+11*i,643-19.27*i),(733+11*i,634-19.27*i)],.14,.01,-.075)
for p in [[(541,396),(546,443)],[(597,361),(597,443)]]:line('Links_optional','Pit',p,7.1,.08,-.11)
for y in [434.7,441,445,451.3]:line('Grid_lanes','Paint',[(576,y),(753,y)],.095,.005,.004)
box('Apron_start','Apron',494,455.7,104,4.8,-.058,.052)
grid=[]
for i in range(8):
 j=1351-5*(i//2);c=Q[j]+N[j]*(2.35 if not i%2 else -2.35);grid.append((c,D[j]))
 for f,l,w,d in [(1,0,.09,1.8),(.5,.9,1,.09),(.5,-.9,1,.09)]:rect('Grid','White',*(c+D[j]*f+N[j]*l),w,d,.005,.009,atan2(*D[j][::-1]))
# Free-standing barrier lines, split at links
wallpaths=[[(388,145),(410,118),(846,118),(886,136),(903,163),(871,304),(806,449),(700,508)],[(389,145),(353,340),(387,443),(412,501)],[(436,237),(480,242),(517,238),(557,208)],[(486,342),(590,306),(677,273),(772,209),(789,148)],[(734,322),(798,285),(836,174)],[(662,333),(688,421),(757,422)],[(447,417),(537,417)],[(560,417),(587,417)],[(608,417),(680,417)],[(435,463),(516,463)],[(516,463),(608,463)],[(608,463),(711,463)]]
palette.update(TyreRed='c32e29',TyreIvory='e5e1d6',Inner='302c29')
stacks=[]
for ix,pts in enumerate(wallpaths):
 part=0
 for segment,(a,b) in enumerate(zip(xy(pts),xy(pts[1:]))):
  u=b-a;d=np.linalg.norm(u);n=max(1,round(d/.659));tangent=u/d;normal=np.array([-tangent[1],tangent[0]])
  for j in range(n):
   center=a+(j+.5)*u/n;col=['TyreIvory','TyreRed'][(part//7)%2];part+=1
   if ix>=9:col=['TyreRed','TyreIvory'][(part//8)%2]
   stacks.append((*center,col,ix))
   if (ix==0 and segment in (0,1,2)) or (ix==1 and segment==0 and j<60):
    sign=-1 if ix==0 else 1
    rect('Tyre_facing',col,*(center+sign*.338*normal),d/n+.001,.027,-.105,.466,atan2(u[1],u[0]))
print('stacks',len(stacks),'painted',sum(c!='Rubber' for x,y,c,i in stacks),'clearance',min((np.linalg.norm(Q-[x,y],axis=1)-H).min()-.36 for x,y,c,i in stacks))
for x,y,w,d,h in [(461,544,42,34,5.5),(510,543,40,33,6.7),(570,544,62,36,5.2),(644,557,56,21,3.6),(663,536,50,14,3.2)]:
 box('Garage','Roof',x,y,w,d,-.06,h);box('Garage','Glass',x,y-d/2,w-.8,.7,.35,h-.95);box('Garage','Steel',x,y,w+2,d+2,h-.2,.32);box('Garage','Roof',x,y,w-1,d-1,h+.12,.09)
 for j in np.arange(x-w/2,x+w/2,8):box('Garage','White',j,y-d/2-.4,.65,1.1,0,h)
 for j in range(3):box('Rooftop','Steel',x-w/4+j*5,y,3,5,h+.23,.42)
palette.update(Leaf='637d43',Lime='86974e',Pine='365a3d',Olive='687441',Fern='47663b',Grass='919656',Slate='303e47',Trim='db4b36',Window='426371',Shade='222e32',Mist='91a39b',RubberA='343437',RubberB='303033',Skid='252629',Asphalt='414144')
# Trunks and the shared random stream are invariant: foliage uses a private RNG.
_vegetation_trees=[]
def tree(x,y):
 a=xy((x,y));h=5+7*r();w=h*(.22+.14*r());rect('Trunks','Bark',*a,.28,.31,-.14,h*.62)
 _vegetation_trees.append((a.copy(),h,w,float(x),float(y)))
 # Consume exactly the former crown draws, preserving later trees, cars and buildings.
 for j in range(5):
  r()
  if j:r()
  r();random.choice(['Pine','Fern','Leaf','Olive','Lime'])
  for _ in range(48):r()
for a,b,n in [((310,64),(913,64),36),((302,110),(266,519),28),((347,126),(303,391),16),((366,621),(677,624),21),((729,606),(1006,115),33),((215,125),(218,512),25)]:
 for p in np.linspace(a,b,n):tree(*(p+np.array([r()-.5,r()-.5])*12))
print(sum(len(f) for v,f,c in geo.values()),flush=True)



# Rounded joins and field details
for name,m,pts,w,z in [('Access','Apron',[(331,530),(389,566),(459,585),(665,585),(708,546),(821,460),(900,305),(928,164),(900,103),(391,100),(353,188),(322,423)],8,-.085)]:
 for p in xy(pts):prism(name,m,[p+w*.5*np.array([cos(i*pi/12),sin(i*pi/12)]) for i in range(24)],z-.03,.031)
for x in range(442,660,6):box('Parking','White',x,589,.22,10,-.082,.012)
for x in [445,457,463,481,493,499,529,535,541,565,589,607,625,631,649]:
 box('Cars','Black',x,589,4,9,-.072,.27);box('Cars',random.choice(['White','Steel','Red','Glass','Roof']),x,589,4.1,9,.19,.61);box('Cars','Glass',x,589,3.85,5,.8,.48);box('Cars','Roof',x,589,3.9,3.7,1.28,.08)
for i in [1,-1]:
 p=xy([(560,937),(1184,-156)])+np.array([.868,-.496])*i*5.98;u=p[1]-p[0];rect('Outer_road','White',*p.mean(axis=0),np.linalg.norm(u),.16,-.078,.01,atan2(u[1],u[0]))
# Safety fence on the outer boundary
for a,b in zip(xy([(376,143),(403,110),(852,110),(895,132),(912,163),(879,305),(811,456)]),xy([(403,110),(852,110),(895,132),(912,163),(879,305),(811,456),(698,510)])):
 u=b-a;d=np.linalg.norm(u)
 for pt in np.linspace(a,b,ceil(d/4)+1):rect('Fence','Steel',*pt,.095,.095,-.13,2.15)
 for z in [.48,1.12,1.96]:rect('Fence','Steel',*((a+b)/2),d,.06,z,.065,atan2(u[1],u[0]))


# Preserve distribution of the existing background trees.
for _ in range(27):random.randint(13,27);random.randint(6,18);r()
# perimeter mesh
outline=xy([(376,143),(403,110),(852,110),(895,132),(912,163),(879,305),(811,456),(698,510)])
for a,b in zip(outline,outline[1:]):
 d=np.linalg.norm(b-a);v=(b-a)/d
 for j in range(1,10):
  z=j*.2;face('Weldmesh','Steel',[(*a,z),(*b,z),(*b,z+.012),(*a,z+.012)])
 for pt in np.linspace(a,b,ceil(d/.24)):
  face('Weldmesh','Steel',[(*pt,.05),(*(pt+v*.012),.05),(*(pt+v*.012),2),(*pt,2)])
for a,b,n in [((170,5),(1080,5),48),((195,34),(154,620),29),((335,694),(774,691),22),((830,644),(1110,128),29)]:
 for pt in np.linspace(a,b,n):tree(*(pt+np.array([r()-.5,r()-.5])*28))
for x,y in [(210,-45),(380,-50),(592,-34),(796,-53),(1060,-88),(50,412),(36,243),(1150,406),(1210,178),(400,810),(540,799)]:
 h=7+r()*10;box('Distant','Mist',x,y,128,70,-.14,h);box('Distant','Steel',x,y,132,74,h-.14,.37)
 for z in np.arange(2,h-1,3):box('Distant','Window',x,y+35,118,.6,z,1.12)

import json
types=json.load(open(os.path.join(os.path.dirname(__file__),'type.json')))
palette.update(Sunflower='f4cb21',Lemon='e5dd30',LED='efffff',Dark='10161d',Grass='73a336',Glow='04fa91',Lamp='deefff')
X,Y=xy((558,443))
def panel(m,x,y,z,w,h,ang=0,name='Sign'):
 v=np.array([-sin(ang),cos(ang),0]);u=np.array([0,0,1]);face(name,m,[np.array([x,y,z])+v*w*i+u*h*j for i,j in [(0,0),(1,0),(1,1),(0,1)]])
def label(text,m,x,y,z,w,h,ang=0):
 for l,r,b,t in types[text]:panel(m,x-sin(ang)*l*w,y+cos(ang)*l*w,z+b*h,(r-l)*w,(t-b)*h,ang,'Lettering')
def rod(p,q,r=.028,name='Truss'):
 p=np.array(p,float);q=np.array(q,float);u=q-p;u/=np.linalg.norm(u);v=np.cross(u,[0,0,1] if abs(u[2])<.95 else [1,0,0]);v*=r/np.linalg.norm(v);w=np.cross(u,v);vs=[v+w,v-w,-v-w,w-v]
 for i in range(4):face(name,'Steel',[p+vs[i-1],p+vs[i],q+vs[i],q+vs[i-1]])
for off in [0,7.7]:
 for i in range(30):rect('Finish','Paint',X+off+.31*(i%2),Y+(i-14.5)*.31,.31,.31,.009,.003)
# Driver facing west. Three paired stays, pit side tower.
for dx in [-.36,.36]:
 for y in [-7.3,-6.5]:rod((X+dx,Y+y,-.13),(X+dx,Y+y,10.55),.052)
 for i in range(14):
  z=i*.74;u=-7.3+.8*(i%2);v=-13.8-u
  rod((X+dx,Y+u,z),(X+dx,Y+v,z+.74));rod((X+dx,Y+u,z),(X+dx,Y+v,z));rod((X+dx,Y-6.5,z),(X-dx,Y-6.5,z+.74))
 for z in [4.52,5.48]:rod((X+dx,Y-6.5,z),(X+dx,Y+6.6,z),.045)
 for j in range(16):rod((X+dx,Y-6.5+j*.82,4.52+.96*(j%2)),(X+dx,Y-6.5+(j+1)*.82,5.48-.96*(j%2)))
 for y,z in [(1.2,7.6),(3.1,9),(5.15,10.4)]:rod((X+dx,Y-6.5,z),(X+dx,Y+y,5.5),.016)
rect('Gantry','White',X+.43,Y+.05,.045,13.2,4.48,1.08)
for m,x,end in [('Slate',.46,1.95),('Lemon',.47,1.62)]:face('Gantry',m,[(X+x,Y+y,z) for y,z in [(-6.54,4.48),(end,4.48),(end-.75,5.56),(-6.54,5.56)]])
for t,y,z,w,h in [('CKC',-5.22,4.83,1.62,.35),('中国卡丁车锦标赛',-3.39,5,3.04,.28),('CHINA KARTING CHAMPIONSHIP',-3.38,4.8,3.02,.105),('北京站',.03,4.93,.78,.21)]:label(t,'Dark',X+.49,Y+y,z,w,h)
rect('Gantry','Sunflower',X,Y-8.5,.87,8.35,2.46,.98);label('CKGP','Dark',X+.46,Y-7.9,2.83,1.62,.36)
for y in [-12.64,-5.27]:
 for i in range(5):
  for j in range(5):
   if (i+j)%2 and (i+j<5 if y<-10 else i+j>=4):panel('Dark',X+.45,Y+y+i*.18,2.47+j*.19,.18,.19)
for y,w in [(-1.62,5.22),(2.12,1.61)]:
 rect('Timing','Dark',X,Y+y,.22,w,3.50 if y<0 else 3.58,.74 if y<0 else .59)
 for s in [-1,1]:rod((X,Y+y+s*(w/2-.06),4.15),(X,Y+y+s*(w/2-.06),4.52),.019)
face('Board','Display',[(X+.12,Y+u,z) for u,z in [(-4.18,3.55),(.94,3.55),(.94,4.19),(-4.18,4.19)]])
for i in range(5):
 for j in range(2):
  y=Y+2.12+(i-2)*.303;z=3.73+.284*j
  def ring(dx,r):return [(X+dx,y+r*cos(k*pi/8),z+r*sin(k*pi/8)) for k in range(16)]
  p=ring(.113,.14);q2=ring(.248,.137)
  for k2 in range(16):face('Visors','Black',[p[k2-1],q2[k2-1],q2[k2],p[k2]])
  face('Lenses','Glow' if i<4 and j else 'Shade',ring(.196,.109))
def flag(x,y,z,a):
 rect('Signals','Black',x,y,.11,.73,z,.52,a);panel('Glow',x+.062*cos(a)+.33*sin(a),y+.062*sin(a)-.33*cos(a),z+.035,.66,.45,a);panel('Dark',x+.07*cos(a)+.31*sin(a),y+.07*sin(a)-.31*cos(a),z+.052,.62,.416,a);label('G','Glow',x+.08*cos(a)+.15*sin(a),y+.08*sin(a)-.15*cos(a),z+.09,.30,.34,a)
flag(X,Y-3.84,2.46,0);rod((X,Y-4.39,2.73),(X,Y-3.84,2.73))
for pos in [(366,318),(414,131),(766,163),(471,411),(867,135),(800,454)]:
 p=xy(pos);i=np.argmin(np.linalg.norm(Q-p,axis=1));v=Q[i-15]-p;a=atan2(v[1],v[0]);rect('Signals','Steel',*p,.12,.12,-.14,3.3);rect('Signals','Concrete',*p,.72,.72,-.14,1.53);flag(*(p+.58*np.array([-sin(a),cos(a)])),1.57,a);rect('Signals','Steel',*p,.06,.58,1.77,.06,a)
# High poles: estimated existing positions and straight-side lighting
poles=xy([(432,285),(488,330),(619,190),(811,269),(773,367),(678,177),(514,357),(626,388),(849,332),(451,196),(418,482),(563,485),(706,418)])
for x,y in poles:
 rod((x,y,-.13),(x,y,13.3),.091,'Lighting')
 for z in [12.15,13.13]:
  for j in range(8):
   a=j*pi/4;u,v=cos(a),sin(a);rod((x,y,z),(x+.76*u,y+.76*v,z),.032,'Lighting');rect('Floodlights','Slate',x+.76*u,y+.76*v,.21,.45,z-.18,.36,a);panel('Lamp',x+.88*u+.19*v,y+.88*v-.19*u,z-.15,.38,.30,a)
# SaMLIn 09:08-09:18, 00:00-00:20. Local placement approximate.
palette.update(Orange='ef631c',Clay='c24c24',Canvas='bbc0bf')
route=[(779,440),(767,445),(752,452),(736,463),(722,476),(712,482),(695,482),(689,481),(685,478),(683,473),(679,470),(672,469),(657,469),(652,470),(648,473),(646,478),(646,493),(644,499),(640,503),(635,506),(616,506),(561,506),(545,506),(539,505),(534,501),(532,496),(532,481),(530,476),(526,472),(521,470),(506,470),(458,470),(442,470),(433,469),(426,465),(422,460),(419,450),(415,439),(410,427),(405,414)]
line('1PIT_Lane','Pit',route,5.4,.09,-.11)
for p in xy(route[1:-1]):prism('1PIT_Lane','Pit',[p+2.7*np.array([cos(i*pi/12),sin(i*pi/12)]) for i in range(24)],-.068,.047)
box('Pit_pad','Pit',590,502,139,37,-.09,.063)
box('Pit_return','Pit',539,470,208,13,-.09,.064)
line('Pit_entry_edge','Paint',[(758,454),(739,468),(723,482),(712,487),(695,487),(686,485),(681,480),(678,475),(673,474),(658,474),(653,477),(651,483),(651,498)],.10,.005,-.015)
line('Pit_exit_edge','Paint',[(527,496),(527,483),(524,477),(517,475),(439,475),(428,472),(419,463),(413,448)],.095,.005,-.015)
def blocks(a,b):
 a,b=xy([a,b]);u=b-a;d=np.linalg.norm(u);n=round(d/1.55);ang=atan2(u[1],u[0]);
 for i in range(n):
  p=a+(i+.5)*u/n;m='Red' if i%2 else 'White'
  for w,h,z in [(.54,.16,-.04),(.42,.39,.12),(.38,.06,.51)]:rect('Pit_blocks',m,*p,d/n-.023,w,z,h,ang)
  rect('Pit_blocks','Shade',*p,.16,.075,.571,.005,ang)
def barrier(points):
 for a,b in zip(points,points[1:]):blocks(a,b)
barrier([(742,466),(724,483),(713,488),(690,488),(682,483),(678,475),(656,475),(652,479),(652,501),(648,508),(641,513)])
barrier([(716,465),(705,474),(692,474),(690,469),(690,465)])
barrier([(617,475),(636,475),(640,479),(640,489),(635,494),(633,494)])
barrier([(546,510),(606,510)])
barrier([(543,494),(539,489),(539,481),(542,477),(563,477)])
barrier([(526,496),(526,488),(523,480),(517,476),(450,476),(435,475),(426,472),(417,464),(411,448)])
barrier([(543,514),(532,511),(524,505),(524,497)])
for x in [701,714]:
 box('Pit_tent','Red',x,495,12.7,12,-.1,2.23)
 for i in range(4):
  pts=[(x-6.5,489),(x-6.5,501),(x+6.5,501),(x+6.5,489)];face('Pit_tent','Red',[(*xy(pts[i-1]),2.13),(*xy(pts[i]),2.13),(*xy((x,495)),3.35)])
box('Entry_screen','Red',679,482,.5,14,.48,1.55)
box('Entry_arrow','Red',681.3,481,.25,4.4,.03,.57)
for j in [-1,1]:rod((*xy((681.5,481.2)),.32+j*.21),(*xy((681.5,479.4)),.32),.039,'Arrow')
box('Arrow','Yellow',681.52,481,.16,3.46,.26,.12)
geo['Arrow'][2][:]=['Yellow']*len(geo['Arrow'][2])
for x,y in [(525,481),(523,479),(521,478),(519,477),(690,475),(692,475)]:
 for j in range(3):prism('Island','White' if x<530 else 'Red',[xy((x,y))+.35*np.array([cos(i*pi/9),sin(i*pi/9)]) for i in range(18)],j*.2,.19)
for y in [494,518]:box('Pit_guard','Orange',588,y,90,.88,-.04,.42);box('Pit_guard','White',588,y,90,.94,.38,.06)
box('Pit_guard','Orange',576,502,66,.85,-.04,.43);box('Pit_guard','White',576,502,66,.92,.39,.065)
for x in range(543,634,10):
 for y in [494,518]:
  box('Canopy','Steel',x,y,.3,.3,-.08,3.95)
  if x<633:
   for j in [0,1]:rod((*xy((x,y)),.55+j*3.15),(*xy((x+10,y)),3.7-j*3.15),.023,'Canopy')
   face('Shed','Canvas',[(*xy((xx,yy)),zz) for xx,yy,zz in [(x,y,3.84),(x+10,y,3.84),(x+10,506,4.45),(x,506,4.45)]])
   box('Canopy','Roof',x+5,y,10,.28,3.51,.36)
  rod((*xy((x,y)),3.78),(*xy((x,506)),4.4),.066,'Canopy')
  box('ShedLights','Lamp',x,506+(y-506)*.75,2.2,.37,3.29,.085)
 rod((*xy((x,494)),3.4),(*xy((x,518)),3.4),.048,'Canopy')
 for j in range(12):
  def ht(k):return 3.4 if k%2 else 4.4-abs(6-k)*.1
  rod((*xy((x,494+2*j)),ht(j)),(*xy((x,496+2*j)),ht(j+1)),.033,'Canopy')
for y in range(495,518,2):box('Roof_rails','Steel',588,y,90,.15,4.38-abs(y-506)*.051,.065)
for x in range(656,674,7):
 box('Entry_mesh','Steel',x,477,.23,.23,0,1.92);box('Entry_mesh','Steel',x+3.5,477,7,.19,1.85,.06)
 for j in range(19):box('Entry_mesh','Steel',x+j*.37,477,.024,.024,.52,1.32)
 for j in range(8):box('Entry_mesh','Steel',x+3.5,477,7,.025,.55+j*.16,.012)
for x in [606,537,652]:
 for i in range(3):
  p=xy((x,510 if x==606 else 491));prism('Pit_tyres','Red' if x==606 else 'Rubber',[p+.33*np.array([cos(j*pi/9),sin(j*pi/9)]) for j in range(18)],i*.19-.02,.18)
# Camera path smoothed locally, independent of the race centerline
road=xy(route);steps=[]
for i in range(1,len(road)-1):
 a,b,c=road[i-1:i+2];steps.extend([(1-t)**2*(a+b)/2+2*t*(1-t)*b+t*t*(b+c)/2 for t in np.arange(0,1,.04)])
steps=np.array([road[0]]+steps+[road[-1]]);dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(steps,axis=0),axis=1))];pitPath=np.array([np.interp(np.linspace(0,dist[-1],1458),dist,u) for u in steps.T]).T
for x,w in [(461,42),(510,40),(570,62)]:
 for z in [.63,3.43]:
  box('Facade','Roof',x,525,w,1,z-.53,2.8)
  for xx in np.arange(x-w/2+2,x+w/2-1,4):box('Facade','Window',xx,524.4,3.45,.38,z,1.94)
rect('GantryPad','Sunflower',X,Y-6.92,1.56,1.72,-.13,1.85);rect('GantryPad','Red',X,Y-6.01,1.56,.14,-.13,1.85)
for lo,hi in [(562,606),(624,711)]:box('Pit_banner','Sunflower',(lo+hi)/2,462.14,hi-lo,.14,-.11,.42)


# Visual vegetation only. Reuse Planting and the exporter's existing foliage materials.
# Delayed until the complete layout exists so road/structure keep-outs cover the pits too.
# No palette overrides: export.py owns leaf albedo and shading.
_vegetation_materials=('Pine','Fern','Leaf','Olive','Lime')
_vegetation_records=[]
_vegetation_roads=[
 (xy([(331,530),(389,566),(459,585),(665,585),(708,546),(821,460),(900,305),(928,164),(900,103),(391,100),(353,188),(322,423),(331,530)]),4.),
 (xy([(560,937),(1184,-156)]),6.5),
 (pitPath,2.7),
 (xy([(541,396),(546,443)]),3.55),
 (xy([(597,361),(597,443)]),3.55)]
_vegetation_boxes=[]
for _name in ('Garage','Facade','Pit_tent','Canopy','Signals','Sign','Gantry','Distant','Entry_screen','Entry_mesh'):
 if _name in geo:
  _verts,_faces,_cols=geo[_name]
  for _face in _faces:
   _points=np.asarray([_verts[i][:2] for i in _face])
   _vegetation_boxes.append((_points.min(0),_points.max(0)))
_vegetation_boxes=np.asarray(_vegetation_boxes)
def _vegetation_segment_gap(center,points):
 a=points[:-1];v=points[1:]-a;d=(v*v).sum(1)
 t=np.clip(((center-a)*v).sum(1)/np.maximum(d,1e-12),0,1)
 return np.linalg.norm(a+t[:,None]*v-center,axis=1).min()
def _vegetation_safe(center,radius):
 # Entire clump footprint stays >=8 m outside the racing surface, keeping sight lines clear.
 if np.min(np.linalg.norm(Q-center,axis=1)-H)<radius+8:return False
 for points,halfwidth in _vegetation_roads:
  if _vegetation_segment_gap(center,points)<radius+halfwidth+3:return False
 # Face AABBs avoid planting through buildings/signs; no collision geometry is changed.
 near=np.maximum(np.maximum(_vegetation_boxes[:,0]-center,center-_vegetation_boxes[:,1]),0)
 return not np.any(np.linalg.norm(near,axis=1)<radius+2)
def _vegetation_clump(center,rx,ry,rz,material,rng,layer):
 radius=1.45*max(rx,ry)
 if not _vegetation_safe(np.asarray(center[:2]),radius):return
 angle=rng.uniform(0,2*pi);lean=np.array([rng.uniform(-.18,.18)*rx,rng.uniform(-.18,.18)*ry])
 rings=[]
 # Small warped pentagonal lobes, not stacked regular hexagonal umbrellas.
 for level,scale in ((-.72,.56),(-.08,1.),(.70,.50)):
  ring=[];twist=rng.uniform(-.22,.22)
  for i in range(5):
   theta=angle+2*pi*i/5+twist+rng.uniform(-.14,.14)
   radial=scale*rng.uniform(.76,1.08)
   delta=np.array([rx*cos(theta),ry*sin(theta)])*radial+lean*level
   ring.append((center[0]+delta[0],center[1]+delta[1],max(-.12,center[2]+rz*(level+rng.uniform(-.10,.10)))))
  rings.append(ring)
 for bottom,top in zip(rings,rings[1:]):
  for i in range(5):face('Planting',material,[bottom[i-1],bottom[i],top[i],top[i-1]])
 face('Planting',material,rings[-1]);face('Planting',material,rings[0][::-1])
 _vegetation_records.append((layer,tuple(center),radius,rx,ry,rz,material))
for _index,(_center,_height,_width,_px,_py) in enumerate(_vegetation_trees):
 _rng=random.Random(7717+round(_px*100)*193+round(_py*100)*389)
 _form=_rng.randrange(4);_phase=_rng.uniform(0,2*pi)
 # Four interleaved silhouettes: upright, spreading, loose/leaning and split crowns.
 _count=(10,12,11,13)[_form]
 for _j in range(_count):
  _f=(_j+.5)/_count;_angle=_phase+_j*2.399963+_rng.uniform(-.4,.4)
  _spread=_width*((.16 if _form==0 else .28)+.18*_rng.random())
  _offset=_spread*np.array([cos(_angle),sin(_angle)])
  if _form==2:_offset+=_width*np.array([.22,-.16])*_f
  _z=_height*(.35+.61*_f)+_rng.uniform(-.22,.22)
  _rx=_width*_rng.uniform(.34,.54)*( .72 if _form==0 else 1.)
  _ry=_rx*_rng.uniform(.68,1.18);_rz=_height*_rng.uniform(.12,.18)*(1.35 if _form==0 else 1.)
  _vegetation_clump((*(_center+_offset),_z),_rx,_ry,_rz,_rng.choice(_vegetation_materials),_rng,'crown')
 # Broken understory groups, not a continuous hedge, at original tree bases.
 for _j in range(_rng.randint(2,4)):
  _angle=_phase+_rng.uniform(0,2*pi);_distance=_rng.uniform(.6,4.8)
  _base=_center+_distance*np.array([cos(_angle),sin(_angle)])
  _rx=_rng.uniform(.8,1.7);_ry=_rx*_rng.uniform(.65,1.2);_rz=_rng.uniform(.35,.8)
  _vegetation_clump((*_base,.90*_rz+.02),_rx,_ry,_rz,_rng.choice(_vegetation_materials),_rng,'understory')
# Irregular low/mid background copses behind the existing tree rows; no added trunks.
_forest_rng=random.Random(80173)
for _a,_b,_count in [((150,-30),(1100,-10),24),((110,25),(92,660),20),((280,735),(820,754),18),((1150,35),(1015,715),22)]:
 for _i in range(_count):
  _f=(_i+_forest_rng.uniform(.05,.95))/_count
  _base=xy((1-_f)*np.array(_a)+_f*np.array(_b))+np.array([_forest_rng.uniform(-6,6),_forest_rng.uniform(-7,7)])
  for _j in range(_forest_rng.randint(2,4)):
   _offset=np.array([_forest_rng.uniform(-3.5,3.5),_forest_rng.uniform(-2,2)])
   _rx=_forest_rng.uniform(1.5,3.1);_ry=_rx*_forest_rng.uniform(.6,1.0);_rz=_forest_rng.uniform(1.3,3.4)
   _vegetation_clump((*(_base+_offset),.9*_rz+.02),_rx,_ry,_rz,_forest_rng.choice(_vegetation_materials),_forest_rng,'backdrop')
