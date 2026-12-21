"""0.3.3 visual paint detail. No IO, RNG side effects or exporter imports.

Integration, owned by exporter maintainer:
    import model as m
    import marking_detail
    marking_detail.apply(m)  # once, before geometry/material collection
At the beginning of export.texture(key), call marking_detail.texture(key).
When not None, encode the returned RGB image using stable-mean opaque mips.
Keep these names VIS_*; never place them in ground/wall collision mappings.
Do not change White, exposure, specularity, normal maps or UV scale globally.

python -B work/ac/marking_detail.py : independent in-memory model self-test;
no files written, no export launched. Requires existing NumPy and Pillow.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

__all__ = ['apply', 'texture']
# Complete whitelist, not a material-wide rewrite of White.
VISUAL_MARKINGS = frozenset({
    'Grid', 'Finish', 'Edge_lines', 'Grid_lanes', 'Grid_return',
    'Pit_entry_edge', 'Pit_exit_edge', 'Parking',
})
REMAP = {'White': 'Paint', 'Paint': 'Paint', 'Faded': 'Faded'}
SIZE = 512
EDGE_METRES = .0014
_MARKER = '_marking_detail_033_applied'


def _field(rng, cells):
    """Periodic C1 value field. No seam-shaped border darkening."""
    src = rng.standard_normal((cells, cells))
    u = np.arange(SIZE)*cells/SIZE
    i = u.astype(int)
    t = u-i
    t = t*t*(3-2*t)
    a = src[i[:, None] % cells, i[None, :] % cells]
    b = src[i[:, None] % cells, (i[None, :]+1) % cells]
    c = src[(i[:, None]+1) % cells, i[None, :] % cells]
    d = src[(i[:, None]+1) % cells, (i[None, :]+1) % cells]
    return ((1-t[:, None])*((1-t)*a+t*b) +
            t[:, None]*((1-t)*c+t*d))


def texture(key):
    """Fresh PIL RGB only for Paint/Faded; no alpha/collision/normal changes."""
    if key not in ('Paint', 'Faded'):
        return None
    rng = np.random.default_rng(3303 if key == 'Paint' else 3317)
    base = np.array((203., 200., 189.) if key == 'Paint' else (184., 184., 176.))
    pigment = _field(rng, 9)
    grain = _field(rng, 103)
    micro = rng.standard_normal((SIZE, SIZE))
    # Sparse shallow mineral pores, not black pits, tears or directional wear.
    pores = np.maximum(-micro-1.6, 0.)
    delta = (1.1*pigment + 1.5*grain + .65*micro - 1.4*pores)
    delta -= delta.mean()
    delta = 5.5*np.tanh(delta/5.5)
    delta -= delta.mean()
    rgb = base + delta[:, :, None]
    return Image.fromarray(np.rint(rgb).clip(0,255).astype('uint8'))


def _detail(vertices, faces, materials):
    """Partition top faces IN their existing plane; never add raised decals.

    A 1.4 mm edge is partitioned into two narrow paint bands. Footprint,
    face winding and Z stay unchanged. Side/bottom faces are not subdivided.
    """
    v = np.asarray(vertices, dtype=float)
    out_v, out_f, out_m = [], [], []
    def face(points, material):
        start = len(out_v)
        out_v.extend(tuple(p) for p in points)
        out_f.append(list(range(start, start+len(points))))
        out_m.append(material)
    for ids, original in zip(faces, materials):
        p = v[ids]
        mat = REMAP.get(original, original)
        normal = np.cross(p[1]-p[0], p[2]-p[0]) if len(p)>=3 else np.zeros(3)
        if (len(p)!=4 or mat!='Paint' or np.ptp(p[:,2])>1e-10 or normal[2]<=1e-12):
            face(p, mat)
            continue
        # Bilinear quad subdivision also fits the slightly skewed edge ribbons.
        width_u = min(np.linalg.norm(p[1]-p[0]), np.linalg.norm(p[2]-p[3]))
        width_v = min(np.linalg.norm(p[3]-p[0]), np.linalg.norm(p[2]-p[1]))
        if min(width_u,width_v)<1e-6:
            face(p,mat)
            continue
        eu, ev = min(.08,EDGE_METRES/width_u), min(.08,EDGE_METRES/width_v)
        us, vs = [0.,eu/2,eu,1-eu,1-eu/2,1.], [0.,ev/2,ev,1-ev,1-ev/2,1.]
        def point(u,w):
            return (1-u)*(1-w)*p[0]+u*(1-w)*p[1]+u*w*p[2]+(1-u)*w*p[3]
        for i,(a,b) in enumerate(zip(us,us[1:])):
            for j,(c,d) in enumerate(zip(vs,vs[1:])):
                # Outer 0.7 mm gently faded; inner band remains legible Paint.
                material = 'Faded' if i in (0,4) or j in (0,4) else 'Paint'
                face([point(a,c),point(b,c),point(b,d),point(a,d)],material)
    return [out_v,out_f,out_m]


def apply(m):
    """Apply once to whitelisted VIS-only objects; return a small audit dict.

    No vertices/faces in physical source objects are touched. Existing white
    markings become Paint locally, not via a global palette replacement.
    """
    if getattr(m,_MARKER,False):
        return {'applied':False,'objects':()}
    changed = {}
    for name in sorted(VISUAL_MARKINGS):
        data = m.geo.get(name)
        if data is not None:
            if len(data[1]) != len(data[2]):
                raise ValueError('Face/material count mismatch: '+name)
            changed[name] = _detail(*data)
    # Build all replacements first; malformed geometry cannot half-apply.
    for name,data in changed.items():
        m.geo[name] = data
    setattr(m,_MARKER,True)
    return {'applied':True,'objects':tuple(changed)}


def _self_test():
    import hashlib
    import pickle
    import runpy
    from pathlib import Path
    from types import SimpleNamespace
    path = Path(__file__).resolve().parent.parent/'public_ride/model.py'
    ns = runpy.run_path(str(path),run_name='marking_model_readonly')
    m = SimpleNamespace(**ns)
    def digest(data):
        return hashlib.sha256(pickle.dumps(data,protocol=5)).hexdigest()
    before = {name:digest(data) for name,data in m.geo.items()}
    palette_before = digest(m.palette)
    def measure(data):
        v,f,_=data;v=np.asarray(v)
        area=0.
        for ids in f:
            p=v[ids]
            for i in range(1,len(p)-1):
                area+=np.linalg.norm(np.cross(p[i]-p[0],p[i+1]-p[0]))/2
        return v.min(0),v.max(0),area
    extents={name:measure(m.geo[name]) for name in VISUAL_MARKINGS if name in m.geo}
    result=apply(m)
    assert result['applied']
    for name in before:
        if name not in VISUAL_MARKINGS:
            assert before[name]==digest(m.geo[name]),name+' changed'
    assert digest(m.palette)==palette_before
    for name,(lo,hi,area) in extents.items():
        a,b,c=measure(m.geo[name])
        np.testing.assert_allclose(a,lo,atol=1e-12,rtol=0)
        np.testing.assert_allclose(b,hi,atol=1e-12,rtol=0)
        np.testing.assert_allclose(c,area,atol=1e-9,rtol=1e-11)
        v,f,mat=m.geo[name]
        assert len(f)==len(mat) and set(mat)<= {'Paint','Faded'}
        for ids in f:
            points=np.asarray([v[i] for i in ids])
            assert np.linalg.norm(np.cross(points[1]-points[0],points[2]-points[0]))>1e-12
    after={name:digest(data) for name,data in m.geo.items()}
    assert not apply(m)['applied']
    assert after=={name:digest(data) for name,data in m.geo.items()}
    for key,base in [('Paint',(203,200,189)),('Faded',(184,184,176))]:
        im=texture(key);a=np.asarray(im)
        assert im.mode=='RGB' and im.size==(SIZE,SIZE)
        assert im.tobytes()==texture(key).tobytes()
        np.testing.assert_allclose(a.mean((0,1)),base,atol=.03)
        assert 1. < a[:,:,0].std() < 3.
        assert abs(a[:,0].mean()-a[:,-1].mean())<.4
        assert abs(a[0].mean()-a[-1].mean())<.4
        print(key,'mean',a.mean((0,1)),'std',a[:,:,0].std(),'range',a.min(),a.max())
    for key in ('White','Asphalt','KerbWhite','Red','Roof',None):
        assert texture(key) is None
    print('PASS: unchanged physical/other objects and palette; bounds/area/Z unchanged; no degenerate faces; idempotent; RGB/determinism/seams/means verified.')
    print('VISUAL_OBJECTS',result['objects'])
    print('No output files written; no exporter imported or executed.')


if __name__=='__main__':
    _self_test()
