"""Wenyu 0.3.2 visual-only surface transitions.

API:
    import model as m
    from edge_detail import apply, texture
    summary = apply(m)  # appends VIS_EdgeDetail_* groups only, idempotent
    image = texture(key)  # RGB for Paver/Infill; otherwise None

Only NumPy/Pillow and stdlib; no automatic model import, exporter execution,
file writes, changes to original meshes, UVs, palettes, Grass or Asphalt.
Paver uses the current 1.85 m UV period and mean sRGB (99,100,93).
Infill delegates to the approved turf.py image, byte for byte: (88,95,72).
Surface detail is discrete rooted solids, not coplanar overlaid decals. Each
footprint fits inside an existing source triangle; bottom vertices penetrate
2 mm and tops rise 2-6 mm (crumbs) or 8-20 mm (short grass). No road marks,
tyre tracks, continuous borders, grids, new materials or collision meshes.

Run python edge_detail.py for independent in-memory model/geometry/texture tests.
"""
from __future__ import annotations

import hashlib
import runpy
from types import SimpleNamespace
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image

__all__ = ['apply', 'texture']
_NAMES = ('VIS_EdgeDetail_Sprigs', 'VIS_EdgeDetail_Granules')
_SEED = 320501
_MAX_TRIANGLES = 6500


def _turf_module():
    # Compile source directly: no import cache, .pyc creation or exporter import.
    source = Path(__file__).with_name('turf.py')
    namespace = {'__file__': str(source), '__name__': '_wenyu_edge_turf'}
    exec(compile(source.read_text(encoding='utf-8-sig'), str(source), 'exec'), namespace)
    return SimpleNamespace(**namespace)


def _noise(rng, size, low, high):
    fy = np.fft.fftfreq(size)[:, None] * size
    fx = np.fft.rfftfreq(size)[None, :] * size
    radius = np.hypot(fx, fy)
    window = np.exp(-.5 * (radius / high) ** 2) * (1 - np.exp(-.5 * (radius / low) ** 4))
    window[0, 0] = 0
    field = np.fft.irfft2(np.fft.rfft2(rng.normal(size=(size, size))) * window, s=(size, size))
    field -= field.mean();field /= field.std()
    return field.astype(np.float32)


def _texture_metrics(image):
    a = np.asarray(image).astype(np.float64)
    seam_x = np.abs(a[:, 0] - a[:, -1]).mean() / np.abs(np.diff(a, axis=1)).mean()
    seam_y = np.abs(a[0] - a[-1]).mean() / np.abs(np.diff(a, axis=0)).mean()
    return dict(size=list(image.size), mean_rgb=a.mean((0, 1)).tolist(),
                std_rgb=a.std((0, 1)).tolist(), seam_over_interior=[float(seam_x), float(seam_y)],
                sha256_rgb=hashlib.sha256(image.tobytes()).hexdigest())


def texture(key):
    """Return a fresh seamless RGB Paver/Infill image; other keys return None."""
    if key == 'Infill':
        return _turf_module().texture('Infill')
    if key != 'Paver':
        return None
    # The model ALREADY has explicit paver/infill cell geometry: don't paint a
    # second brick grid into this albedo. Just mineral grain and muted weathering.
    size = 1024
    rng = np.random.default_rng(_SEED + 9)
    broad = _noise(rng, size, 2.5, 9.)
    weather = _noise(rng, size, 9., 32.)
    grain = _noise(rng, size, 65., 230.)
    micro = rng.normal(0, 1, (size, size)).astype(np.float32)
    gain = 1.1 * broad + 1.8 * weather + 1.55 * grain + .75 * micro
    rgb = np.array([99., 100., 93.], dtype=np.float32) + gain[:, :, None]
    moss = np.clip((weather - .65) / 2.5, 0, 1) * .15
    earth = np.clip((-weather + .35 * broad - .8) / 2.3, 0, 1) * .18
    rgb += moss[:, :, None] * np.array([-8., -3., -7.])
    rgb += earth[:, :, None] * np.array([2., -2., -5.])
    # Small irregular pores, not white speckles or baked directional shadows.
    rgb -= np.clip(-grain - 1.05, 0, 1.7)[:, :, None] * 1.6
    rgb += np.array([99., 100., 93.]) - rgb.mean((0, 1), dtype=np.float64)
    packed = np.floor(np.clip(rgb, 60, 140) + rng.random(rgb.shape)).astype(np.uint8)
    return Image.fromarray(packed)


def _triangles(group):
    vertices, faces, materials = group
    v = np.asarray(vertices, dtype=np.float64)
    index = []
    for face in faces:
        index.extend((face[0], face[j], face[j + 1]) for j in range(1, len(face) - 1))
    if not index:
        return np.empty((0, 3, 3))
    return v[np.asarray(index, dtype=np.int32)]


def _road_clearance(m, points):
    return float(np.min(np.linalg.norm(points[:, None, :2] - m.Q[None, :, :], axis=2) - m.H))



def _blocked_surfaces(m):
    # Low-count world grid for other driveable surfaces and painted markings.
    # Detail must not appear through an access/pit lane over an older edge strip.
    names = ('1ROAD_Main', '1PIT_Lane', 'Pit_pad', 'Pit_return', 'Access', 'Outer_road',
             'Links_optional', 'Apron_start', 'Edge_lines', 'Grid_lanes', 'Grid',
             'Grid_return', 'Finish', 'Pit_entry_edge', 'Pit_exit_edge')
    grid = {}
    for name in names:
        if name not in m.geo:
            continue
        for tri in _triangles(m.geo[name]):
            lo, hi = tri[:, :2].min(0), tri[:, :2].max(0)
            if abs(np.cross(tri[1] - tri[0], tri[2] - tri[0])[2]) < 1e-10:
                continue
            a = np.floor((lo - .035) / 2).astype(int)
            b = np.floor((hi + .035) / 2).astype(int)
            for x in range(a[0], b[0] + 1):
                for y in range(a[1], b[1] + 1):
                    grid.setdefault((x, y), []).append((tri, lo, hi))
    return grid


def _occluded(grid, centre, radius):
    a = np.floor((centre[:2] - radius) / 2).astype(int)
    b = np.floor((centre[:2] + radius) / 2).astype(int)
    for x in range(a[0], b[0] + 1):
        for y in range(a[1], b[1] + 1):
            for tri, lo, hi in grid.get((x, y), ()):
                if np.any(centre[:2] + radius < lo) or np.any(centre[:2] - radius > hi):
                    continue
                normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                # Conservative expanded triangle: false positives omit a tiny
                # patch, rather than let visual vegetation invade a marking.
                distance = []
                for i in range(3):
                    p, q = tri[i, :2], tri[(i + 1) % 3, :2]
                    v = q - p
                    sign = 1 if normal[2] > 0 else -1
                    distance.append(sign * (v[0] * (centre[1] - p[1]) - v[1] * (centre[0] - p[0])) / max(np.linalg.norm(v), 1e-12))
                if min(distance) >= -radius:
                    z = tri[0, 2] - np.dot(centre[:2] - tri[0, :2], normal[:2]) / normal[2]
                    if z >= centre[2] - .015:
                        return True
    return False


def _local_patch(tri, rng):
    # Strictly interior barycentric origin, with radius capped by all 3 XY edges.
    weights = rng.uniform(.25, 1., 3);weights /= weights.sum()
    centre = weights @ tri
    distances = []
    for i in range(3):
        a, b = tri[i, :2], tri[(i + 1) % 3, :2]
        v = b - a
        distances.append(abs(v[0] * (centre[1] - a[1]) - v[1] * (centre[0] - a[0])) / max(np.linalg.norm(v), 1e-12))
    radius = min(rng.uniform(.012, .032), min(distances) * .72)
    if radius < .0035:
        return None
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    if abs(normal[2]) < 1e-9:
        return None
    # Exact height on source triangle, not the analytic smooth surface above it.
    def height(xy):
        delta = np.asarray(xy) - centre[:2]
        return centre[2] - np.sum(delta * normal[:2], axis=-1) / normal[2]
    return centre, radius, height


def _face(group, material, points):
    v, f, c = group
    points = np.asarray(points, dtype=np.float64)
    if np.cross(points[1] - points[0], points[2] - points[0])[2] < 0:
        points = points[::-1]
    f.append(list(range(len(v), len(v) + len(points))))
    v.extend(tuple(map(float, p)) for p in points);c.append(material)


def apply(m):
    """Append restrained visual edge details; return counts, do nothing on repeat.

    Source model coordinates are X/Y horizontal, Z up. Existing exporter maps
    unknown groups to VIS_*; these explicit VIS groups are not in kind or wall.
    The only materials used are existing Infill, Paver and Bark. Construction
    is staged locally before committing, with a hard triangle budget.
    """
    if any(name in m.geo for name in _NAMES):
        if not all(name in m.geo for name in _NAMES):
            raise ValueError('Partial VIS edge detail already exists')
        return dict(status='already_applied', added_triangles=0)
    required = ('Pavers', 'Grass_grid', 'Verge_grass')
    missing = [k for k in required if k not in m.geo]
    if missing:
        raise ValueError('Missing source surfaces: ' + ', '.join(missing))
    used_materials = {material for group in m.geo.values() for material in group[2]}
    if not {'Paver', 'Infill', 'Bark'}.issubset(used_materials):
        raise ValueError('Existing Paver/Infill/Bark materials are required')
    rng = np.random.default_rng(_SEED)
    blocked = _blocked_surfaces(m)
    groups = {name: [[], [], []] for name in _NAMES}
    triangles = 0;counts = {};min_clearance = float('inf');max_height = 0.
    # No additions on Grass proper or the main kerb/markings: use the boundary
    # strips only. Scattered material incursions break the Paver/Infill seam.
    for source, density in [('Pavers', 1.0), ('Grass_grid', 1.25), ('Verge_grass', .40)]:
        tri = _triangles(m.geo[source])
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.abs(cross[:, 2]) * .5
        centres = tri.mean(axis=1)
        # Incommensurate world-coordinate modulation avoids a constant dotted border.
        patch = .35 + .65 * np.clip(.5 + .32 * np.sin(centres[:, 0] * .53 + np.sin(centres[:, 1] * .27))
                                   + .25 * np.sin(centres[:, 1] * .79 - centres[:, 0] * .21), 0, 1)
        selected = np.flatnonzero(rng.random(len(tri)) < np.minimum(area * density * patch, .65))
        counts[source] = 0
        for index in selected:
            local = _local_patch(tri[index], rng)
            if local is None:
                continue
            centre, radius, height = local
            # Stay off other nearby track loops as well as this source strip.
            if _road_clearance(m, centre[None, :]) < radius + .40:
                continue
            if _occluded(blocked, centre, radius):
                continue
            if source == 'Verge_grass':
                nearest = int(np.argmin(np.linalg.norm(m.Q - centre[:2], axis=1)))
                side = 1 if np.dot(centre[:2] - m.Q[nearest], m.N[nearest]) > 0 else -1
                row = m.edge_rows[side][nearest]
                offset = np.linalg.norm(centre[:2] - m.Q[nearest]) - m.H[nearest]
                # Restrict to 24 cm around the paving/grass join, not general turf.
                if abs(offset - row['width'] - m.EDGE_PAVER_WIDTH) > .24:
                    continue
            sprig = source != 'Verge_grass' and rng.random() < .52
            n = 3 if sprig else 4
            if triangles + n > _MAX_TRIANGLES:
                continue
            phase = rng.uniform(0, 2 * np.pi)
            angles = phase + np.arange(n) * (2 * np.pi / n) + rng.uniform(-.13, .13, n)
            radii = radius * rng.uniform(.62, 1., n)
            xy = centre[:2] + np.c_[np.cos(angles), np.sin(angles)] * radii[:, None]
            base = np.c_[xy, height(xy) - .002]
            lift = rng.uniform(.008, .020) if sprig else rng.uniform(.0025, .006)
            top = np.array([*centre[:2], height(centre[:2]) + lift])
            material = 'Infill' if sprig else ('Paver' if source == 'Grass_grid' and rng.random() < .48 else 'Bark')
            group = groups[_NAMES[0] if sprig else _NAMES[1]]
            # Unequal embedded roots and raised centre form closed-in-surface solids,
            # not coincident triangles or floating flat cards; no new physics faces.
            for i in range(n):
                _face(group, material, [base[i - 1], base[i], top])
            triangles += n;counts[source] += 1
            max_height = max(max_height, float(lift))
            min_clearance = min(min_clearance, _road_clearance(m, np.vstack([base, top])))
    if not triangles:
        raise ValueError('No eligible edge surface points')
    for name in _NAMES:
        m.geo[name] = groups[name]
    return dict(status='applied', added_triangles=triangles,
                added_patches=counts, min_main_road_clearance_m=min_clearance,
                max_relief_above_source_m=max_height, new_materials=0,
                physics_groups_modified=0)


def _digest_group(group):
    v, f, c = group
    h = hashlib.sha256(np.asarray(v, dtype='<f8').tobytes())
    h.update(json.dumps(f, separators=(',', ':')).encode());h.update('|'.join(c).encode())
    return h.hexdigest()


def _self_test():
    import contextlib
    import io
    import runpy
    here = Path(__file__).resolve().parent
    src = here.parent / 'public_ride/model.py'
    model = type('ReadOnlyTestModel', (), {})()
    with contextlib.redirect_stdout(io.StringIO()):
        data = runpy.run_path(str(src), run_name='_independent_edge_test_model')
    model.__dict__.update(data)
    before = {name: _digest_group(g) for name, g in model.geo.items()}
    palette = dict(model.palette)
    original_materials = {material for group in model.geo.values() for material in group[2]}
    geometry_count = sum(len(f) - 2 for g in model.geo.values() for f in g[1])
    random_state = random.getstate();np_state = np.random.get_state()
    started = time.perf_counter();report = apply(model)
    report['apply_seconds'] = round(time.perf_counter() - started, 3)
    assert all(_digest_group(model.geo[name]) == digest for name, digest in before.items())
    assert model.palette == palette
    assert {material for group in model.geo.values() for material in group[2]} == original_materials
    assert set(model.geo) - set(before) == set(_NAMES)
    assert all(name.startswith('VIS_') and not name[0].isdigit() for name in _NAMES)
    assert report['added_triangles'] <= _MAX_TRIANGLES
    assert report['min_main_road_clearance_m'] >= .40
    assert report['max_relief_above_source_m'] <= .020
    hashes = {name: _digest_group(model.geo[name]) for name in _NAMES}
    twin = type('RepeatabilityModel', (), {})()
    twin.__dict__.update(model.__dict__)
    twin.geo = {name: group for name, group in model.geo.items() if name not in _NAMES}
    apply(twin)
    assert hashes == {name: _digest_group(twin.geo[name]) for name in _NAMES}
    assert apply(model)['status'] == 'already_applied'
    assert hashes == {name: _digest_group(model.geo[name]) for name in _NAMES}
    for name in _NAMES:
        vertices, faces, materials = model.geo[name]
        vertices = np.asarray(vertices)
        assert np.isfinite(vertices).all()
        for face in faces:
            a, b, c = vertices[face]
            assert np.cross(b - a, c - a)[2] > 1e-10
        assert set(materials) <= {'Paver', 'Infill', 'Bark'}
    assert texture('Grass') is None and texture('Asphalt') is None and texture(None) is None
    result = {}
    for key in ('Paver', 'Infill'):
        im = texture(key)
        assert isinstance(im, Image.Image) and im.mode == 'RGB'
        assert im.tobytes() == texture(key).tobytes()
        metrics = _texture_metrics(im)
        target = np.array([99, 100, 93] if key == 'Paver' else [88, 95, 72])
        assert np.max(np.abs(np.array(metrics['mean_rgb']) - target)) < .05
        assert max(metrics['seam_over_interior']) < 1.4
        result[key] = metrics
    assert texture('Infill').tobytes() == _turf_module().texture('Infill').tobytes()
    assert random.getstate() == random_state
    current = np.random.get_state()
    assert current[0] == np_state[0] and np.array_equal(current[1], np_state[1]) and current[2:] == np_state[2:]
    report.update(status='PASS', original_groups_unchanged=len(before),
                  original_triangles=geometry_count,
                  triangle_increase_pct=100 * report['added_triangles'] / geometry_count,
                  idempotent=True, deterministic=True, textures=result, formal_export_executed=False)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    _self_test()
