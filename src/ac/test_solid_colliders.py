"""Read-only geometry tests. Run: python -B src/ac/test_solid_colliders.py"""
from pathlib import Path
import hashlib
import ast
import types
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE.parent/'public_ride'))


def load(path, name):
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), module.__dict__)
    return module


def hits_segment(a, b, triangles):
    """Two-sided Moller-Trumbore, including endpoints, with AABB broadphase."""
    a, b = np.asarray(a), np.asarray(b)
    lo, hi = np.minimum(a, b)-1e-9, np.maximum(a, b)+1e-9
    t = triangles[np.all(triangles.max(axis=1) >= lo, axis=1) &
                  np.all(triangles.min(axis=1) <= hi, axis=1)]
    if not len(t):
        return False
    e1, e2 = t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]
    direction = b-a
    h = np.cross(np.broadcast_to(direction, e2.shape), e2)
    det = np.einsum('ij,ij->i', e1, h)
    valid = np.abs(det) > 1e-12
    inv = np.zeros_like(det)
    inv[valid] = 1/det[valid]
    s = a-t[:, 0]
    u = np.einsum('ij,ij->i', s, h)*inv
    q = np.cross(s, e1)
    v = q@direction*inv
    along = np.einsum('ij,ij->i', e2, q)*inv
    return bool(np.any(valid & (u >= -1e-9) & (v >= -1e-9) &
                       (u+v <= 1+1e-9) & (along >= -1e-9) & (along <= 1+1e-9)))


def vertical_heights(point, triangles):
    """All surface intersections on a Z-up line, independent of face winding."""
    t = np.asarray(triangles)
    if not len(t):
        return []
    inside = (np.all(t[:, :, :2].min(axis=1) <= point+1e-9, axis=1) &
              np.all(t[:, :, :2].max(axis=1) >= point-1e-9, axis=1))
    t = t[inside]
    if not len(t):
        return []
    a, b = t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]
    d = point-t[:, 0, :2]
    det = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
    valid = abs(det) > 1e-12
    inv = np.zeros_like(det)
    inv[valid] = 1/det[valid]
    u = (d[:, 0]*b[:, 1]-d[:, 1]*b[:, 0])*inv
    v = (a[:, 0]*d[:, 1]-a[:, 1]*d[:, 0])*inv
    valid &= (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1+1e-8)
    z = t[:, 0, 2] + u*a[:, 2] + v*b[:, 2]
    return sorted(set(np.round(z[valid], 6)))


def pit_vertical_audit(m, impl, exporter):
    """Read exporter mapping/face predicate as AST; never import the exporter.

    Report ALL original objects crossing the eight pit lines, including visual
    overheads, plus the actual physical subset selected by current mappings.
    """
    tree = ast.parse(exporter.read_text(encoding='utf-8'))
    mappings = {}
    predicate = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('kind', 'wall'):
                    mappings[target.id] = ast.literal_eval(node.value)
                if isinstance(target, ast.Name) and target.id == 'visual_only':
                    predicate = compile(ast.Expression(node.value), str(exporter), 'eval')
    centers = [m.xy((547+11*i, 506)) for i in range(8)]
    result = [[] for _ in centers]
    for name, (vertices, faces, _) in m.geo.items():
        verts = np.asarray(vertices)
        if not len(verts) or not any(np.all(p >= verts[:, :2].min(0)-1e-8) and
                                     np.all(p <= verts[:, :2].max(0)+1e-8) for p in centers):
            continue
        triangles = impl._source(m, name)
        original_faces = np.repeat(np.arange(len(faces)), [len(f)-2 for f in faces])
        physical_source = (name != 'Site' and
                           (name in mappings.get('wall', set()) or name in mappings.get('kind', {})))
        for i, point in enumerate(centers):
            xy = triangles[:, :, :2]
            candidate = np.all(xy.min(1) <= point+1e-8, axis=1) & np.all(xy.max(1) >= point-1e-8, axis=1)
            selection = triangles[candidate]
            heights = vertical_heights(point, selection)
            if not heights:
                continue
            physical = []
            if physical_source:
                flags = []
                for face_id in original_faces[candidate]:
                    f = faces[face_id]
                    visual = bool(eval(predicate, {'np': np, '__builtins__': {}},
                                       {'name': name, 'verts': verts, 'f': f})) if predicate else False
                    flags.append(not visual)
                flags = np.asarray(flags, dtype=bool)
                if name in mappings.get('kind', {}):
                    normal_z = np.cross(selection[:, 1]-selection[:, 0],
                                        selection[:, 2]-selection[:, 0])[:, 2]
                    flip_top = name in {'1ROAD_Main', '1KERB_Apex', '1KERB_Exit',
                                        'Verge', 'Pavers', 'Grass_grid', 'Verge_grass'}
                    flags &= (abs(normal_z) if flip_top else normal_z) > 1e-9
                physical = vertical_heights(point, selection[flags])
            result[i].append((name, heights, physical))
    return result


class SolidCollidersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = [HERE/'solid_colliders.py', HERE/'export.py',
                     HERE.parent/'public_ride/model.py']
        cls.before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in cls.paths}
        cls.m = load(cls.paths[2], 'model_readonly')
        cls.impl = load(cls.paths[0], 'solid_readonly')
        cls.shape_before = {n: tuple(map(len, v)) for n, v in cls.m.geo.items()}
        cls.proxies = cls.impl.build(cls.m)
        # The second half is reversed, so only test each unique face once.
        cls.t = np.concatenate([t[:len(t)//2] for t in cls.proxies.values()])

    def test_contract_and_double_sides(self):
        self.assertGreater(len(self.proxies), 20)
        for name, t in self.proxies.items():
            self.assertTrue(name.startswith('1WALL_Proxy_'))
            self.assertTrue(name.isascii())
            self.assertEqual(t.shape[1:], (3, 3))
            self.assertEqual(t.dtype, np.dtype('float64'))
            self.assertTrue(np.isfinite(t).all())
            self.assertEqual(len(t) % 2, 0)
            np.testing.assert_array_equal(t[len(t)//2:], t[:len(t)//2, [0, 2, 1]])
            area = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1)
            self.assertTrue(np.all(area > 1e-9), name)

    def test_existing_collision_not_repeated(self):
        for source in self.impl.EXISTING_WALL_SOURCES:
            self.assertNotIn('1WALL_Proxy_' + source, self.proxies)
        self.assertFalse(any('Stacks' in n or 'wallpaths' in n for n in self.proxies))
        for source in self.impl.VISUAL_PROXY_SOURCES:
            self.assertIn('1WALL_Proxy_' + source, self.proxies)

    def test_model_and_disk_untouched_and_deterministic(self):
        self.assertEqual(self.shape_before, {n: tuple(map(len, v)) for n, v in self.m.geo.items()})
        again = self.impl.build(self.m)
        self.assertEqual(list(again), list(self.proxies))
        for name in again:
            np.testing.assert_array_equal(again[name], self.proxies[name])
        for p in self.paths:
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), self.before[str(p)])

    def test_gantry_frames_and_clearance(self):
        m = self.m
        for i, dx in enumerate((-.36, .36)):
            t = self.proxies[f'1WALL_Proxy_GantryFrame_{i:02}']
            self.assertAlmostEqual(t[:, :, 2].min(), 1.72)
            self.assertAlmostEqual(t[:, :, 2].max(), 10.55)
            self.assertTrue(hits_segment((m.X+dx-.2, m.Y-6.9, 2.1),
                                         (m.X+dx+.2, m.Y-6.9, 2.1), t))
        # Cantilever has no far-side ground post. Do not invent one.
        for y in np.linspace(-4.2, 6.6, 24):
            self.assertFalse(hits_segment((m.X-.8, m.Y+y, .4),
                                          (m.X+.8, m.Y+y, .4), self.t))
        self.assertAlmostEqual(self.proxies['1WALL_Proxy_Timing'][:, :, 2].min(), 3.5)
        self.assertAlmostEqual(self.proxies['1WALL_Proxy_Gantry'][:, :, 2].min(), 2.46)
        # Beam/gantry main fascia really starts at 4.48; side sign is separate.
        fascia = self.proxies['1WALL_Proxy_Gantry']
        mid = fascia[np.all(fascia[:, :, 1] > m.Y-4, axis=1)]
        self.assertGreaterEqual(mid[:, :, 2].min(), 4.48)

    def test_fence_and_entry_wall_contacts(self):
        m = self.m
        for i, (a,b) in enumerate(zip(m.outline, m.outline[1:])):
            u = b-a
            n = np.array([-u[1], u[0]])/np.linalg.norm(u)
            c = (a+b)/2
            self.assertTrue(hits_segment((*tuple(c-n*.5), .6),
                                         (*tuple(c+n*.5), .6),
                                         self.proxies[f'1WALL_Proxy_PerimeterMesh_{i:02}']))
        for source in ['Entry_screen', 'Entry_arrow', 'Facade', 'Pit_banner']:
            self.assertGreater(len(self.proxies['1WALL_Proxy_'+source]), 0)

    def test_race_and_pit_routes_open(self):
        m = self.m
        # Full lap, both lateral lanes, and full smoothed pit route at kart height.
        for lateral in (0., -.99, .99):
            p = m.Q + m.N*(m.H*lateral)[:, None]
            for a,b in zip(p, np.roll(p, -1, axis=0)):
                self.assertFalse(hits_segment((*a, .35), (*b, .35), self.t),
                                 f'race lane obstruction, lateral={lateral}, point={a}')
        path = m.pitPath
        d = np.gradient(path, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        normal = np.c_[-d[:, 1], d[:, 0]]
        for lateral in (-.65, 0., .65):
            p = path + normal*lateral
            for a,b in zip(p, p[1:]):
                self.assertFalse(hits_segment((*a, .35), (*b, .35), self.t),
                                 f'pit route obstruction near {a}')
        access = m.xy([(331,530),(389,566),(459,585),(665,585),
                       (708,546),(821,460),(900,305),(928,164),
                       (900,103),(391,100),(353,188),(322,423),(331,530)])
        for a,b in zip(access, access[1:]):
            self.assertFalse(hits_segment((*a, .35), (*b, .35), self.t),
                             f'access road obstruction near {a}')

    def test_pit_overheads_are_visual_only(self):
        self.assertEqual(self.impl.PIT_OVERHEAD_VISUAL_ONLY,
                         {'Shed', 'ShedLights', 'Roof_rails'})
        for source in self.impl.PIT_OVERHEAD_VISUAL_ONLY:
            self.assertIn(source, self.m.geo)
            self.assertIn(source, self.impl.KEEP_VISUAL_ONLY)
            self.assertNotIn(source, self.impl.VISUAL_PROXY_SOURCES)
            self.assertNotIn('1WALL_Proxy_' + source, self.proxies)
        for source in ('Facade', 'Floodlights', 'Rooftop', 'Entry_mesh'):
            self.assertIn('1WALL_Proxy_' + source, self.proxies)

    def test_pit_ground_to_sky_has_no_proxy(self):
        # Complete vertical ray, not the former ground-to-1.1 m check.
        # Test the center and a kart footprint around every AC_PIT.
        for i in range(8):
            c = self.m.xy((547+11*i, 506))
            for dx in (-.45, 0., .45):
                for dy in (-.45, 0., .45):
                    p = c + [dx, dy]
                    self.assertEqual(vertical_heights(p, self.t), [],
                                     f'AC_PIT_{i} overhead at offset {dx, dy}')

    def test_exporter_pit_vertical_lines(self):
        # This also detects a remaining high Canopy face from export.py.
        self.__class__.pit_audit = pit_vertical_audit(self.m, self.impl, HERE/'export.py')
        for i, objects in enumerate(self.pit_audit):
            above = [(name, [z for z in physical if z > .05])
                     for name, visual, physical in objects if any(z > .05 for z in physical)]
            self.assertEqual(above, [], f'AC_PIT_{i}: remaining mapped collision {above}')
            grounds = [z for name, visual, physical in objects for z in physical if -.2 < z < .05]
            self.assertTrue(grounds, f'AC_PIT_{i}: missing mapped pit ground')

    def test_start_and_pit_bays_open(self):
        m = self.m
        centers = [c for c, d in m.grid] + [m.xy((547+11*i, 506)) for i in range(8)]
        for c in centers:
            for dx in (-.45, 0., .45):
                for dy in (-.45, 0., .45):
                    p = c + [dx,dy]
                    self.assertFalse(hits_segment((*p,-.12), (*p,1.1), self.t),
                                     f'occupied spawn/bay at {p}')


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SolidCollidersTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        p = SolidCollidersTest.proxies
        print('PROXY_ENTITIES', len(p), 'DOUBLE_SIDED_TRIANGLES', sum(map(len, p.values())))
        for i, objects in enumerate(SolidCollidersTest.pit_audit):
            print(f'AC_PIT_{i} SKY_AUDIT', objects)
        print('No model/export changes; no exporter imported or executed.')
    raise SystemExit(not result.wasSuccessful())
