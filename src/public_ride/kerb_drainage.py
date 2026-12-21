"""0.4.3 wide-kerb recessed drainage, no RNG/import/export side effects.
Original quad perimeter is preserved at external longitudinal edges. Internal
station splits are shared by neighbouring transverse strips, not by pavers.
"""
import numpy as np
PERIOD=.300
LAND=.200
DEPTH=.002
# A 100mm opening: 40mm gentle ramp, 20mm flat floor, 40mm ramp.
PHASES=(0.,.200,.240,.260,.300)
AUDIT=[]

def ease(x):
 x=np.clip(x,0.,1.)
 return x*x*x*(10.+x*(-15.+6.*x))

def groove(s):
 p=np.remainder(np.asarray(s),PERIOD)
 return np.minimum(np.clip((p-LAND)/.040,0.,1.),np.clip((PERIOD-p)/.040,0.,1.))

def cuts(s0,s1):
 out=[0.,1.]
 for k in range(int(np.floor(s0/PERIOD))-1,int(np.ceil(s1/PERIOD))+1):
  for p in PHASES:
   q=k*PERIOD+p
   if s0+1e-9<q<s1-1e-9:out.append((q-s0)/(s1-s0))
 a=np.sort(np.asarray(out))
 return a[np.r_[True,np.diff(a)>1e-8]]

def subdivide(points,u0,u1,s0,s1,total,blend0,blend1):
 """Return triangles replacing ONE original, outward-unspecified quad.
 points: [station0/u0, station1/u0, station1/u1, station0/u1].
 """
 p=np.asarray(points,float);ts=cuts(s0,s1)
 def at(t,v):
  q=(1-t)*(1-v)*p[0]+t*(1-v)*p[1]+t*v*p[2]+(1-t)*v*p[3]
  u=u0+(u1-u0)*v;s=s0+(s1-s0)*t
  # 120mm-ish lateral shoulders plus original 2.4m longitudinal feather.
  lateral=ease(u/.09)*ease((1-u)/.09)
  ends=ease(min(s,total-s)/min(2.4,total*.5))
  blend=(1-t)*blend0+t*blend1
  q[2]-=DEPTH*float(groove(s))*lateral*ends*blend
  return q
 left=[at(t,0.) for t in ts];right=[at(t,1.) for t in ts]
 if u0==0.:
  # The external edge uses exactly its original two vertices. Fan only in
  # the narrow fading shoulder; segmented interior edge matches next strip.
  left=[p[0],p[1]]
  poly=left+right[::-1]
  return [[poly[0],poly[j],poly[j+1]] for j in range(1,len(poly)-1)]
 if u1==1.:
  right=[p[3],p[2]]
  poly=left+right[::-1]
  return [[poly[-1],poly[j],poly[j+1]] for j in range(len(poly)-2)]
 out=[]
 for j in range(len(ts)-1):
  a,b,c,d=left[j],left[j+1],right[j+1],right[j]
  out.extend([[a,b,c],[a,c,d]])
 return out
