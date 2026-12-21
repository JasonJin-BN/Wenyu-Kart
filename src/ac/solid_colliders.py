"""Additive solid colliders for the public_ride model; no import/export side effects.

build(m) returns Blender-world metres, Z up, already double-sided. Do not
transform axes here: export.py applies (x, z, -y) to ALL groups later.

Integration handoff (Adams):
* Keep EXISTING_WALL_SOURCES in export.wall, including Truss, Lighting,
  Garage, GantryPad, Pit_blocks, Island and Pit_tyres. Never re-add them.
* Leave VISUAL_PROXY_SOURCES, Entry_mesh and Weldmesh as VIS_*; their
  missing contact is supplied here. Do not also add them to export.wall.
* Use register_collision_proxies(build(m)) BEFORE keys/materials/chunks.
  The current exporter already has this hook and a dedicated collision
  material; do not also add these arrays manually or reverse them again.
* Keep proxies active=True and visible=True for collision scene traversal,
  but renderable=False and shadows=False. Keep the visual source meshes.
* Pit-shelter roof, roof rails and lamps must stay visual-only. export.py
  owns filtering the high Canopy beams/braces; keep its upright columns.
  Gantry tower inserts fill the open support frames, not their rod skin/base.

Parked Cars and distant scenery Distant remain decorative; neither is a
fixed track barrier. Foliage, lettering and emitting lamp faces are not
solid structures. Tree trunks, pole-light housings and garage roof hardware
are included. Pit-shelter overheads are excluded so pit spawning cannot
select their roof instead of the ground. wallpaths/stacks belong to exporter.
"""
from __future__ import annotations

import numpy as np

EXISTING_WALL_SOURCES = frozenset({
    'Pit_blocks', 'Island', 'Pit_guard', 'Pit_tyres', 'GantryPad', 'Garage',
    'Pit_tent', 'Fence', 'Canopy', 'Signals', 'Lighting', 'Truss',
})
# Exact source triangles, not an aggregate AABB around disconnected objects.
VISUAL_PROXY_SOURCES = (
    'Gantry', 'Timing', 'Board', 'Facade', 'Entry_screen', 'Entry_arrow',
    'Arrow', 'Pit_banner', 'Entry_mesh', 'Rooftop', 'Floodlights', 'Trunks',
)
# Keep visual meshes, but never reintroduce their contact via another mapping.
PIT_OVERHEAD_VISUAL_ONLY = frozenset({'Shed', 'ShedLights', 'Roof_rails'})
KEEP_VISUAL_ONLY = (frozenset(VISUAL_PROXY_SOURCES) | {'Weldmesh'} |
                    PIT_OVERHEAD_VISUAL_ONLY)


def _clean_double(triangles: np.ndarray) -> np.ndarray:
    t = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    if not np.isfinite(t).all():
        raise ValueError('Non-finite collider coordinates')
    t = t[np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1) > 1e-12]
    if not len(t):
        return np.empty((0, 3, 3), dtype=np.float64)
    # Remove exact duplicate/opposite source faces BEFORE making two sides.
    rounded = np.round(t, 10)
    order = np.lexsort((rounded[:, :, 2], rounded[:, :, 1], rounded[:, :, 0]), axis=1)
    canonical = np.take_along_axis(rounded, order[:, :, None], axis=1)
    _, first = np.unique(canonical.reshape(-1, 9), axis=0, return_index=True)
    t = t[np.sort(first)]
    return np.ascontiguousarray(np.concatenate((t, t[:, [0, 2, 1]])))


def _source(m, name: str) -> np.ndarray:
    # get(), rather than defaultdict indexing: never mutate m.geo.
    data = m.geo.get(name)
    if data is None:
        return np.empty((0, 3, 3), dtype=np.float64)
    vertices, faces, _ = data
    v = np.asarray(vertices, dtype=np.float64)
    ids = [(f[0], f[j], f[j+1]) for f in faces for j in range(1, len(f)-1)]
    return v[np.asarray(ids, dtype=np.int64)] if ids else np.empty((0, 3, 3))


def _quad(a, b, c, d):
    return np.asarray([[a, b, c], [a, c, d]], dtype=np.float64)


def _box(lo, hi):
    x, y, z = lo
    X, Y, Z = hi
    v = np.asarray([(x,y,z), (X,y,z), (X,Y,z), (x,Y,z),
                    (x,y,Z), (X,y,Z), (X,Y,Z), (x,Y,Z)], dtype=np.float64)
    ids = np.asarray([(0,3,2), (0,2,1), (4,5,6), (4,6,7),
                      (0,1,5), (0,5,4), (1,2,6), (1,6,5),
                      (2,3,7), (2,7,6), (3,0,4), (3,4,7)])
    return v[ids]


def build(m) -> dict[str, np.ndarray]:
    """Return additive, hidden collision surfaces; do not modify the model.

    Independent original objects stay independent. No convex hull or site-wide
    box is allowed: such a hull would close gates, race lanes or service bays.
    """
    result: dict[str, np.ndarray] = {}

    def put(label, triangles):
        name = '1WALL_Proxy_' + label
        if name in result:
            raise ValueError('Duplicate collider name: ' + name)
        t = _clean_double(triangles)
        if len(t):
            result[name] = t

    assert not EXISTING_WALL_SOURCES.intersection(VISUAL_PROXY_SOURCES)
    for source in VISUAL_PROXY_SOURCES:
        put(source, _source(m, source))

    # Real model: two X-separated support frames on the PIT side, four corner
    # rods in total. No post exists at the opposite end of the cantilever.
    # Fill only each frame's interior above the already-solid GantryPad.
    # Insets meet the inner faces of the +/-0.052 m existing vertical rods.
    if m.geo.get('GantryPad') is not None and m.geo.get('Truss') is not None:
        base_top = float(np.asarray(m.geo['GantryPad'][0])[:, 2].max())
        for index, dx in enumerate((-.36, .36)):
            put(f'GantryFrame_{index:02}', _box(
                (m.X+dx-.025, m.Y-7.248, base_top),
                (m.X+dx+.025, m.Y-6.552, 10.55)))

    # Fill perimeter mesh openings, retaining the existing physical Fence
    # posts/rails. Only consecutive outline points: never close its open ends.
    if m.geo.get('Weldmesh') is not None:
        points = np.asarray(m.outline, dtype=np.float64)
        for i, (a, b) in enumerate(zip(points, points[1:])):
            put(f'PerimeterMesh_{i:02}', _quad(
                (*a, .05), (*b, .05), (*b, 2.), (*a, 2.)))

    # Entry_mesh contains three 7-image-unit lattice panels at y=477.
    # The opening below the visible lattice (.52 m) and both panel ends stay
    # open; existing source boxes above provide their exact posts/rails.
    if m.geo.get('Entry_mesh') is not None:
        for i, x in enumerate((656, 663, 670)):
            a, b = m.xy([(x, 477), (x+7, 477)])
            put(f'EntryLattice_{i:02}', _quad(
                (*a, .52), (*b, .52), (*b, 1.85), (*a, 1.85)))

    return result
