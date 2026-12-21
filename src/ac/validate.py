#!/usr/bin/env python3
"""Turing: independent read-only KN5 v6 validation, using Python and NumPy.

    python -B src/ac/validate.py
    python -B src/ac/validate.py path/to/track.kn5 --json

Default: <project>/content/tracks/wenyu_kart/wenyu_kart.kn5.
Exit 0: pass; 1: failed checks; 2: input/dependency/CLI error. No files written.
--json emits JSON to stdout; --strict treats warnings as failures.

Wire-layout references (independently implemented, no runtime dependency):
https://github.com/gro-ove/actools/blob/master/AcTools/Kn5File/Kn5Basic.cs
https://github.com/gro-ove/actools/blob/master/AcTools/Kn5File/Kn5Writer.cs
https://github.com/gro-ove/actools/blob/master/AcTools/ExtendedBinaryWriter.cs
https://github.com/gro-ove/actools/blob/master/AcTools.ExtraKn5Utils/Kn5Utils/Kn5NodeUtils.cs

Little endian, Int32 UTF-8 byte lengths (not 7-bit), 44-byte mesh vertices,
UInt16 indices, v6 extra Int32. Row vectors: world = local @ parent;
translation M41..M43. Type 2 has no local matrix. Complete hierarchy and EOF
are checked. DDS checks headers and exact face/array/mipmap payload sizes,
not image decompression. Unknown DDS formats fail explicitly.

Project policy, separate from wire-format requirements: static node types
1/2; AC_TIME_{0,1,2}_{L,R}; AC_PIT_0..7; AC_START_0..7; AC_HOTLAP_START_0.
Markers are active type-1 leaf dummies with rigid Y-up world frames. Rays
along -Y intersect actual transformed indexed triangles. The closest active
physical mesh must be 1ROAD* or 1PIT*, with upward geometric and interpolated
vertex normals. No axis, winding or normal is silently flipped. Geometry
uses cross(v1-v0,v2-v0). Y-up is tested via geometry and marker frames; KN5
has no coordinate-system label. Placement/slope tolerances are project
acceptance settings, not actools format constants. See --help for overrides.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any
try:
    import numpy as np
except ImportError:
    print('ERROR: NumPy required: python -m pip install numpy', file=sys.stderr)
    raise SystemExit(2)


class FormatError(ValueError):
    """Invalid byte structure, including file offset and record context."""


@dataclass
class Report:
    issues: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    spawns: list = field(default_factory=list)

    def issue(self, level, code, where, message):
        self.issues.append(dict(level=level, code=code, where=where, message=message))

    def check(self, ok, code, where, message):
        if not bool(ok):
            self.issue('error', code, where, message)
        return bool(ok)


class Reader:
    def __init__(self, data):
        self.data, self.pos, self.context = memoryview(data), 0, 'header'

    @property
    def left(self):
        return len(self.data) - self.pos

    def fail(self, message):
        raise FormatError(f'0x{self.pos:08x} [{self.context}]: {message}')

    def take(self, n):
        if n < 0 or n > self.left:
            self.fail(f'need {n} bytes; {self.left} remain')
        start = self.pos
        self.pos += n
        return self.data[start:self.pos]

    def scalar(self, fmt):
        return struct.unpack('<' + fmt, self.take(struct.calcsize('<' + fmt)))[0]

    def i32(self):
        return self.scalar('i')

    def u32(self):
        return self.scalar('I')

    def boolean(self):
        value = self.scalar('B')
        if value not in (0, 1):
            self.fail(f'invalid Boolean byte {value}')
        return bool(value)

    def count(self, minimum=1, unsigned=False):
        value = self.u32() if unsigned else self.i32()
        if value < 0 or value > self.left // minimum:
            self.fail(f'impossible count {value} (minimum {minimum} bytes/item)')
        return value

    def string(self):
        raw = self.take(self.count())
        try:
            value = bytes(raw).decode('utf-8', errors='strict')
        except UnicodeDecodeError as exc:
            self.fail(f'invalid UTF-8: {exc}')
        if '\x00' in value:
            self.fail('embedded NUL in string')
        return value

    def floats(self, n):
        return np.frombuffer(self.take(n * 4), dtype='<f4').astype(np.float64)


@dataclass
class Node:
    name: str
    kind: int
    offset: int
    path: str
    active: bool
    world: Any
    children: int
    vertices: Any = None
    indices: Any = None
    material: int = -1
    lod: Any = None
    sphere: Any = None


def validate_dds(blob, where, report):
    """Complete subresource storage accounting, without extracting textures."""
    def need(ok, message):
        if not ok:
            raise ValueError(message)
    try:
        need(len(blob) >= 128, 'DDS header needs 128 bytes')
        need(bytes(blob[:4]) == b'DDS ', 'missing DDS magic')
        h = struct.unpack_from('<31I', blob, 4)
        size, flags, height, width, pitch, depth, mip_count = h[:7]
        pfsize, pfflags, fourcc, bits, rm, gm, bm, am = h[18:26]
        caps, caps2 = h[26:28]
        need(size == 124 and pfsize == 32, 'DDS header/pixel-format sizes must be 124/32')
        need(flags & 0x1007 == 0x1007 and caps & 0x1000, 'required DDS flags/caps missing')
        need(0 < width <= 16384 and 0 < height <= 16384, 'invalid DDS dimensions')
        need(not (flags & 8 and flags & 0x80000), 'both PITCH and LINEARSIZE set')
        need(not flags & 0x800000 or depth > 0, 'depth flag with zero depth')
        if not flags & 0x20000:
            need(mip_count in (0, 1), 'mipmap count without MIPMAPCOUNT flag')
        mips = max(1, mip_count)
        need(mips <= max(width, height, depth or 1).bit_length(), 'too many mip levels')
        if mips > 1:
            need(flags & 0x20000 and caps & 0x400008 == 0x400008,
                 'mip chain needs MIPMAPCOUNT, COMPLEX and MIPMAP caps')
        offset, surfaces, block, bpp = 128, 1, 0, 0
        volume, cube = bool(caps2 & 0x200000), bool(caps2 & 0x200)
        need(not (cube and volume), 'DDS cannot be cube and volume')
        need(cube or not caps2 & 0xfc00, 'cube face flags without CUBEMAP')
        if cube:
            surfaces = (caps2 & 0xfc00).bit_count()
            need(surfaces > 0 and width == height, 'cube requires square declared faces')
        if volume:
            need(flags & 0x800000 and depth > 0, 'volume requires depth flag and depth')
        else:
            need(depth in (0, 1), 'non-volume depth > 1')
        if cube or volume:
            need(caps & 8, 'cube/volume requires COMPLEX cap')
        code = struct.pack('<I', fourcc)
        if pfflags & 4:
            blocks = {b'DXT1': 8, b'DXT2': 16, b'DXT3': 16, b'DXT4': 16,
                      b'DXT5': 16, b'ATI1': 8, b'BC4U': 8, b'BC4S': 8,
                      b'ATI2': 16, b'BC5U': 16, b'BC5S': 16}
            if code == b'DX10':
                need(len(blob) >= 148, 'truncated DX10 header')
                dxgi, dimension, misc, array_size, misc2 = struct.unpack_from('<5I', blob, 128)
                offset = 148
                need(0 < array_size <= 2048, 'invalid DDS array size')
                need(dimension in (2, 3, 4), 'invalid DX10 resource dimension')
                need(misc2 & ~7 == 0 and (misc2 & 7) <= 4, 'invalid DX10 alpha mode')
                if dimension == 2:
                    need(height == 1 and not cube and not volume and not misc & 4,
                         'invalid DX10 1D texture')
                if dimension == 4:
                    need(volume and array_size == 1 and not misc & 4, 'invalid DX10 volume')
                else:
                    need(not volume, 'DX10 non-3D texture marked as volume')
                if misc & 4:
                    need(dimension == 3 and cube and surfaces == 6, 'DX10 cube needs six faces')
                else:
                    need(not cube, 'DX10 and legacy cube flags disagree')
                surfaces *= array_size
                if 70 <= dxgi <= 72 or 79 <= dxgi <= 81:
                    block = 8
                elif 73 <= dxgi <= 78 or 82 <= dxgi <= 84 or 94 <= dxgi <= 99:
                    block = 16
                else:
                    ranges = [(1, 4, 128), (5, 8, 96), (9, 22, 64), (23, 47, 32),
                              (48, 59, 16), (60, 65, 8), (67, 67, 32),
                              (85, 86, 16), (87, 93, 32), (115, 115, 16)]
                    bpp = next((n for a, b, n in ranges if a <= dxgi <= b), 0)
                    need(bpp > 0, f'unsupported DXGI format {dxgi}')
            elif code in blocks:
                block = blocks[code]
            else:
                bpp = {36: 64, 110: 64, 111: 16, 112: 32, 113: 64,
                       114: 32, 115: 64, 116: 128}.get(fourcc, 0)
                need(bpp > 0, f'unsupported DDS FourCC {code!r} ({fourcc})')
        else:
            need(pfflags & (0x40 | 0x20000 | 2), 'unsupported DDS pixel-format flags')
            need(bits in (8, 16, 24, 32), f'unsupported pixel bit count {bits}')
            bpp = bits
            masks = [rm, gm, bm, am]
            need(all(m < (1 << bits) for m in masks), 'mask exceeds pixel bits')
            need(all(not (a & b) for i, a in enumerate(masks) for b in masks[i + 1:]),
                 'overlapping channel masks')
            for mask in masks:
                if mask:
                    shifted = mask // (mask & -mask)
                    need(shifted & (shifted + 1) == 0, 'noncontiguous channel mask')
            if pfflags & 0x40:
                need(rm and gm and bm, 'RGB format needs R/G/B masks')
            if pfflags & 0x20000:
                need(rm, 'luminance format needs luminance mask')
            if pfflags & 3:
                need(am, 'alpha format needs alpha mask')
        expected, top_size = 0, 0
        for level in range(mips):
            w, hh = max(1, width >> level), max(1, height >> level)
            d = max(1, depth >> level) if volume else 1
            if block:
                length = max(1, (w + 3) // 4) * max(1, (hh + 3) // 4) * block * d
            else:
                row = (w * bpp + 7) // 8
                if level == 0 and flags & 8:
                    need(pitch >= row, f'pitch {pitch} smaller than {row}')
                    row = pitch
                length = row * hh * d
            if level == 0:
                top_size = length
            expected += length
        if flags & 0x80000:
            need(pitch == top_size, f'linear size {pitch}, computed {top_size}')
        expected = offset + surfaces * expected
        need(len(blob) == expected, f'DDS length {len(blob)}, expected {expected} including all mips/faces')
        report.stats.setdefault('dds', []).append(dict(name=where, width=width,
            height=height, mips=mips, surfaces=surfaces, bytes=len(blob)))
    except (ValueError, struct.error) as exc:
        report.issue('error', 'DDS', where, str(exc))


def parse_kn5(data, report):
    r = Reader(data)
    if bytes(r.take(6)) != b'sc6969':
        r.fail('invalid magic, expected sc6969')
    version = r.i32()
    if version != 6:
        r.fail(f'expected KN5 v6, got {version}')
    extra = r.i32()  # Opaque v6 field; not a texture count.
    report.stats.update(file_bytes=len(data), version=version, header_extra=extra)
    textures, texture_names = {}, set()
    texture_count = r.count(12)
    for i in range(texture_count):
        r.context = f'texture[{i}]'
        flag, name = r.i32(), r.string()
        blob = r.take(r.u32())
        report.check(flag in (0, 1), 'TEXTURE_FLAG', name, f'active flag is {flag}')
        report.check(bool(name), 'TEXTURE_NAME', r.context, 'empty texture name')
        report.check(name.casefold() not in texture_names, 'TEXTURE_DUPLICATE', name,
                     'duplicate embedded texture name (case-insensitive)')
        texture_names.add(name.casefold())
        textures[name] = flag == 1 and len(blob) > 0
        report.check(len(blob) > 0, 'TEXTURE_EMPTY', name, 'empty embedded DDS')
        validate_dds(blob, name, report)
    materials, material_names = [], set()
    material_count = r.count(22)
    for i in range(material_count):
        r.context = f'material[{i}]'
        name, shader = r.string(), r.string()
        blend, alpha, depth = r.scalar('B'), r.boolean(), r.i32()
        report.check(bool(name) and bool(shader), 'MATERIAL_NAME', r.context,
                     'material name and shader must be nonempty')
        report.check(name not in material_names, 'MATERIAL_DUPLICATE', name,
                     'duplicate material name changes actools dictionary material IDs')
        material_names.add(name)
        report.check(blend in (0, 1, 2) and depth in (0, 1, 2), 'MATERIAL_MODE', name,
                     f'blend={blend}, depth={depth}; expected 0..2')
        properties = set()
        for _ in range(r.count(44)):
            prop, values = r.string(), r.floats(10)
            report.check(bool(prop) and prop not in properties, 'PROPERTY_NAME', name,
                         f'empty or duplicate property {prop!r}')
            properties.add(prop)
            report.check(np.isfinite(values).all(), 'PROPERTY_FINITE', name,
                         f'non-finite property {prop!r}')
        mappings, slots = set(), set()
        for _ in range(r.count(12)):
            sampler, slot, texture = r.string(), r.i32(), r.string()
            report.check(bool(sampler) and sampler not in mappings, 'SAMPLER', name,
                         f'empty or duplicate sampler {sampler!r}')
            report.check(slot >= 0 and slot not in slots, 'SAMPLER_SLOT', name,
                         f'invalid or duplicate slot {slot}')
            mappings.add(sampler)
            slots.add(slot)
            report.check(texture in textures, 'TEXTURE_REFERENCE', name,
                         f'{sampler}: embedded DDS {texture!r} not found (exact name)')
            if texture in textures:
                report.check(textures[texture], 'TEXTURE_INACTIVE', name,
                             f'{sampler}: DDS {texture!r} inactive or empty')
        materials.append(dict(name=name, shader=shader, blend=blend, alpha=alpha))
    report.check(material_count > 0, 'MATERIALS_EMPTY', 'materials', 'no materials')
    report.check(texture_count > 0, 'TEXTURES_EMPTY', 'textures', 'no embedded DDS textures')
    nodes = []
    # Iterative preorder: parent matrix, effective active, siblings left, parent path.
    stack = [(np.eye(4), True, 1, '')]
    while stack:
        parent, parent_active, remaining, parent_path = stack.pop()
        if remaining > 1:
            stack.append((parent, parent_active, remaining - 1, parent_path))
        r.context = f'node[{len(nodes)}] under {parent_path or "/"}'
        offset, kind = r.pos, r.i32()
        if kind not in (1, 2):
            r.fail(f'node type {kind}; this static-track profile requires types 1/2')
        name, children, active = r.string(), r.count(13), r.boolean()
        path = parent_path + '/' + name
        r.context = path
        report.check(bool(name), 'NODE_NAME', path, 'empty node name')
        world = parent
        if kind == 1:
            local = r.floats(16).reshape(4, 4)
            report.check(np.isfinite(local).all(), 'MATRIX_FINITE', path, 'non-finite matrix')
            report.check(np.allclose(local[:, 3], [0, 0, 0, 1], atol=1e-5, rtol=0),
                         'MATRIX_AFFINE', path, 'row-vector last column must be (0,0,0,1)')
            world = local @ parent
            report.check(np.isfinite(world).all(), 'WORLD_FINITE', path, 'non-finite world matrix')
            if np.isfinite(world).all():
                report.check(abs(np.linalg.det(world[:3, :3])) > 1e-10,
                             'MATRIX_SINGULAR', path, 'singular world matrix')
        node = Node(name, kind, offset, path, parent_active and active, world, children)
        if kind == 2:
            r.boolean()  # CastShadows
            r.boolean()  # IsVisible (collision is independent of visibility).
            r.boolean()  # IsTransparent
            node.vertices = r.floats(r.count(44, unsigned=True) * 11).reshape(-1, 11)
            ni = r.count(2, unsigned=True)
            node.indices = np.frombuffer(r.take(ni * 2), dtype='<u2')
            node.material = r.u32()
            r.u32()  # Layer
            node.lod, node.sphere = r.floats(2), r.floats(4)
            r.boolean()  # IsRenderable (not a collision switch).
            report.check(children == 0, 'MESH_CHILDREN', path,
                         'type-2 mesh must be a leaf for actools scene traversal')
        nodes.append(node)
        if children:
            stack.append((world, node.active, children, path))
    report.check(r.left == 0, 'TRAILING_BYTES', 'EOF', f'{r.left} unconsumed bytes at 0x{r.pos:08x}')
    report.check(nodes[0].kind == 1, 'ROOT_TYPE', '/', 'root must be type 1')
    report.stats.update(textures=texture_count, materials=material_count,
                        nodes=len(nodes), consumed_bytes=r.pos,
                        node_types=dict(Counter(str(n.kind) for n in nodes)))
    return nodes, materials


@dataclass
class Surface:
    name: str
    triangles: Any
    normals: Any
    face_normals: Any
    minimum: Any
    maximum: Any


def validate_meshes(nodes, materials, report, args):
    surfaces, bounds = [], []
    total_vertices = total_triangles = 0
    for node in nodes:
        if node.kind != 2:
            continue
        v, idx, where = node.vertices, node.indices, node.path
        total_vertices += len(v)
        total_triangles += len(idx) // 3
        report.check(node.material < len(materials), 'MATERIAL_INDEX', where,
                     f'material ID {node.material} outside 0..{len(materials)-1}')
        report.check(np.isfinite(node.lod).all() and 0 <= node.lod[0] <= node.lod[1],
                     'LOD', where, f'invalid LOD interval {node.lod.tolist()}')
        sf = node.sphere
        sphere_valid = report.check(np.isfinite(sf).all() and sf[3] >= 0,
                                   'SPHERE', where, f'invalid sphere {sf.tolist()}')
        finite = report.check(np.isfinite(v).all(), 'VERTEX_FINITE', where,
                              'non-finite position/normal/UV/tangent')
        nonempty = report.check(len(v) > 0 and len(idx) > 0, 'MESH_EMPTY', where,
                                'no vertices or indices')
        aligned = report.check(len(idx) % 3 == 0, 'TRIANGLE_COUNT', where,
                               f'{len(idx)} indices is not a multiple of 3')
        indices_ok = report.check(not len(idx) or (len(v) > 0 and int(idx.max()) < len(v)),
                                 'VERTEX_INDEX', where, 'index references nonexistent vertex')
        if not finite or not nonempty:
            continue
        positions, normals = v[:, :3], v[:, 3:6]
        lengths = np.linalg.norm(normals, axis=1)
        bad = np.abs(lengths - 1) > args.normal_tolerance
        report.check(not bad.any(), 'NORMAL_LENGTH', where,
                     f'{int(bad.sum())} non-unit normals; lengths {lengths.min():.6g}..{lengths.max():.6g}')
        zero = np.linalg.norm(v[:, 8:11], axis=1) < 1e-8
        if zero.any():
            report.issue('warning', 'TANGENT_ZERO', where, f'{int(zero.sum())} zero tangents')
        if sphere_valid:
            farthest = np.linalg.norm(positions - sf[:3], axis=1).max()
            tolerance = max(args.sphere_tolerance, float(sf[3]) * 1e-5)
            report.check(farthest <= sf[3] + tolerance, 'SPHERE_ENCLOSURE', where,
                         f'local radius={sf[3]:.6g}, farthest vertex={farthest:.6g}, tolerance={tolerance:.6g} m')
        if not aligned or not indices_ok or not np.isfinite(node.world).all():
            continue
        linear = node.world[:3, :3]
        try:
            inv_t = np.linalg.inv(linear).T
        except np.linalg.LinAlgError:
            continue  # MATRIX_SINGULAR is already reported.
        wp = positions @ linear + node.world[3, :3]
        wn = normals @ inv_t
        wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-30)
        if not report.check(np.isfinite(wp).all() and np.isfinite(wn).all(),
                            'WORLD_GEOMETRY', where, 'non-finite world geometry'):
            continue
        bounds.append(np.stack((wp.min(axis=0), wp.max(axis=0))))
        faces = idx.reshape(-1, 3)
        for start in range(0, len(faces), 100000):
            f = faces[start:start + 100000]
            tri = wp[f]
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            area2 = np.linalg.norm(cross, axis=1)
            degenerate = area2 <= 1e-10
            report.check(not degenerate.any(), 'DEGENERATE_TRIANGLE', where,
                         f'{int(degenerate.sum())} zero-area triangles in batch {start}')
            agreement = np.einsum('ij,ij->i', cross, wn[f].sum(axis=1))
            reversed_faces = (~degenerate) & (agreement <= 1e-8 * area2)
            report.check(not reversed_faces.any(), 'NORMAL_WINDING', where,
                         f'{int(reversed_faces.sum())} triangles have opposed/perpendicular normals in batch {start}')
        if node.active and re.match(r'^[1-9]', node.name):
            tri = wp[faces]
            fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
            if node.name.startswith(('1ROAD', '1PIT')):
                down_faces = fn[:, 1] <= 1e-6
                down_normals = wn[np.unique(idx), 1] <= 1e-6
                report.check(not down_faces.any() and not down_normals.any(),
                             'DRIVABLE_Y_UP', where,
                             f'{int(down_faces.sum())} non-upward ground triangles; '
                             f'{int(down_normals.sum())} non-upward used vertex normals')
            surfaces.append(Surface(node.name, tri, wn[faces], fn,
                                    tri[:, :, [0, 2]].min(axis=1), tri[:, :, [0, 2]].max(axis=1)))
    report.check(total_triangles > 0, 'NO_GEOMETRY', 'scene', 'no mesh triangles')
    for prefix in ('1ROAD', '1PIT'):
        report.check(any(s.name.startswith(prefix) for s in surfaces), 'SURFACE_MISSING', prefix,
                     f'no active physical mesh named {prefix}*')
    report.stats.update(vertices=total_vertices, triangles=total_triangles, physical_meshes=len(surfaces))
    if bounds:
        report.stats['world_bounds'] = [np.min([b[0] for b in bounds], axis=0).tolist(),
                                        np.max([b[1] for b in bounds], axis=0).tolist()]
    return surfaces


def ray_ground(position, surfaces, below_tolerance):
    """Return topmost hits, keeping ties and bad-facing/obstructing surfaces."""
    hits, xz = [], position[[0, 2]]
    for s in surfaces:
        candidates = np.flatnonzero(np.all(xz >= s.minimum - 1e-7, axis=1) &
                                    np.all(xz <= s.maximum + 1e-7, axis=1))
        for start in range(0, len(candidates), 100000):
            ids = candidates[start:start + 100000]
            t = s.triangles[ids]
            a, e1, e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            det = e1[:, 0] * e2[:, 2] - e1[:, 2] * e2[:, 0]
            valid = np.abs(det) > 1e-12
            safe = np.where(valid, det, 1)
            dx, dz = xz[0] - a[:, 0], xz[1] - a[:, 2]
            u = (dx * e2[:, 2] - dz * e2[:, 0]) / safe
            v = (e1[:, 0] * dz - e1[:, 2] * dx) / safe
            y = a[:, 1] + u * e1[:, 1] + v * e2[:, 1]
            valid &= (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
            valid &= y <= position[1] + below_tolerance
            for j in np.flatnonzero(valid):
                normal = ((1-u[j]-v[j]) * s.normals[ids[j], 0] +
                          u[j] * s.normals[ids[j], 1] + v[j] * s.normals[ids[j], 2])
                normal /= max(float(np.linalg.norm(normal)), 1e-30)
                hits.append(dict(mesh=s.name, triangle=int(ids[j]), y=float(y[j]),
                                 face_up=float(s.face_normals[ids[j], 1]), normal_up=float(normal[1])))
    if not hits:
        return []
    highest = max(h['y'] for h in hits)
    return [h for h in hits if highest - h['y'] <= 1e-5]


def validate_markers(nodes, surfaces, report, args):
    by_name = defaultdict(list)
    for node in nodes:
        by_name[node.name].append(node)
    expected = {f'AC_TIME_{i}_{side}' for i in range(3) for side in ('L', 'R')}
    spawn_names = [f'AC_{kind}_{i}' for kind in ('PIT', 'START') for i in range(8)]
    spawn_names.append('AC_HOTLAP_START_0')
    expected.update(spawn_names)
    pattern = re.compile(r'^AC_(?:TIME(?:_|$)|PIT(?:_|$)|START(?:_|$)|HOTLAP(?:_|$))')
    for name in by_name:
        if pattern.match(name.upper()) and name not in expected:
            report.issue('error', 'MARKER_UNEXPECTED', name, 'unexpected marker index, spelling or case')
    good = {}
    marker_up = math.cos(math.radians(args.max_marker_tilt))
    for name in sorted(expected):
        found = by_name.get(name, [])
        if not report.check(len(found) == 1, 'MARKER_COUNT', name,
                            f'expected exactly one marker, found {len(found)}'):
            continue
        node = found[0]
        report.check(node.kind == 1 and node.children == 0, 'MARKER_TYPE', name,
                     'marker must be a type-1 leaf dummy')
        report.check(node.active, 'MARKER_INACTIVE', name, 'marker or ancestor inactive')
        if not np.isfinite(node.world).all():
            continue
        basis = node.world[:3, :3]
        report.check(np.allclose(basis @ basis.T, np.eye(3), atol=1e-3, rtol=0)
                     and np.linalg.det(basis) > 0, 'MARKER_FRAME', name,
                     'world frame must be rigid, unit-scale and non-reflected')
        up = basis[1] / max(float(np.linalg.norm(basis[1])), 1e-30)
        report.check(up[1] >= marker_up, 'MARKER_Y_UP', name,
                     f'local +Y dot global +Y = {up[1]:.6g}')
        good[name] = node
    centres = []
    for i in range(3):
        left, right = good.get(f'AC_TIME_{i}_L'), good.get(f'AC_TIME_{i}_R')
        if left is None or right is None:
            continue
        a, b = left.world[3, :3], right.world[3, :3]
        width = float(np.linalg.norm((b-a)[[0, 2]]))
        report.check(width > 0.1, 'GATE_WIDTH', f'AC_TIME_{i}', f'gate XZ width {width:.6g} m <= 0.1 m')
        centres.append((i, (a+b)/2))
    for j, (i, centre) in enumerate(centres):
        for k, other in centres[j+1:]:
            report.check(np.linalg.norm((centre-other)[[0, 2]]) > 0.1,
                         'GATE_DUPLICATE', f'AC_TIME_{i}/AC_TIME_{k}', 'coincident gate XZ centres')
    min_up = math.cos(math.radians(args.max_slope))
    for name in spawn_names:
        if name not in good:
            continue
        position = good[name].world[3, :3]
        result = dict(name=name, position=position.tolist(), hits=[])
        report.spawns.append(result)
        hits = ray_ground(position, surfaces, args.below_tolerance)
        if not report.check(bool(hits), 'SPAWN_NO_GROUND', name,
                            f'no physical triangle below {position.tolist()} along -Y'):
            continue
        result['hits'] = hits
        gap = float(position[1] - hits[0]['y'])
        result['gap_m'] = gap
        report.check(-args.below_tolerance-1e-7 <= gap <= args.max_spawn_gap,
                     'SPAWN_GAP', name, f'ground gap {gap:.6g} m outside '
                     f'[-{args.below_tolerance}, {args.max_spawn_gap}]')
        for hit in hits:
            report.check(hit['mesh'].startswith(('1ROAD', '1PIT')), 'SPAWN_SURFACE', name,
                         f'closest physical triangle is {hit["mesh"]!r}, not 1ROAD* or 1PIT*')
            report.check(hit['face_up'] >= min_up and hit['normal_up'] >= min_up,
                         'SPAWN_GROUND_UP', name,
                         f'{hit["mesh"]} triangle {hit["triangle"]}: geometric +Y='
                         f'{hit["face_up"]:.6g}, interpolated normal +Y={hit["normal_up"]:.6g}; '
                         f'both must be >= {min_up:.6g}')
    # Different families may share a location; duplicates within a family fail.
    for family in ('PIT', 'START'):
        group = [good[f'AC_{family}_{i}'] for i in range(8) if f'AC_{family}_{i}' in good]
        for i, first in enumerate(group):
            for second in group[i+1:]:
                distance = np.linalg.norm(first.world[3, :3] - second.world[3, :3])
                report.check(distance > 0.1, 'SPAWN_DUPLICATE', family,
                             f'{first.name} and {second.name} are {distance:.6g} m apart')
    report.stats.update(timing_pairs=len(centres), pits=sum(f'AC_PIT_{i}' in good for i in range(8)),
                        starts=sum(f'AC_START_{i}' in good for i in range(8)),
                        hotlap='AC_HOTLAP_START_0' in good)


def arguments(argv=None):
    default = Path(__file__).resolve().parents[2] / 'content/tracks/wenyu_kart/wenyu_kart.kn5'
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('kn5', nargs='?', type=Path, default=default)
    p.add_argument('--json', action='store_true', help='emit JSON to stdout')
    p.add_argument('--strict', action='store_true', help='warnings also cause exit code 1')
    p.add_argument('--max-spawn-gap', type=float, default=3.0, help='maximum gap in metres (default 3)')
    p.add_argument('--below-tolerance', type=float, default=0.02, help='allowed penetration in metres (default .02)')
    p.add_argument('--max-slope', type=float, default=60.0, help='ground tilt in degrees (default 60)')
    p.add_argument('--max-marker-tilt', type=float, default=15.0, help='marker tilt in degrees (default 15)')
    p.add_argument('--normal-tolerance', type=float, default=0.05, help='unit-normal length error (default .05)')
    p.add_argument('--sphere-tolerance', type=float, default=0.01, help='sphere enclosure error, metres (default .01)')
    args = p.parse_args(argv)
    for key in ('max_spawn_gap', 'below_tolerance', 'normal_tolerance', 'sphere_tolerance',
                'max_slope', 'max_marker_tilt'):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0:
            p.error(f'--{key.replace("_", "-")} must be finite and nonnegative')
    if args.max_slope >= 90 or args.max_marker_tilt >= 90:
        p.error('angle limits must be less than 90 degrees')
    if args.normal_tolerance >= 1:
        p.error('--normal-tolerance must be less than 1')
    return args


def main(argv=None):
    args, report = arguments(argv), Report()
    report.stats['input'] = str(args.kn5)
    report.stats['policy'] = {k: getattr(args, k) for k in
        ('strict', 'max_spawn_gap', 'below_tolerance', 'max_slope', 'max_marker_tilt',
         'normal_tolerance', 'sphere_tolerance')}
    input_error = False
    try:
        data = args.kn5.read_bytes()
    except OSError as exc:
        report.issue('error', 'INPUT', str(args.kn5), str(exc))
        input_error = True
    else:
        try:
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                nodes, materials = parse_kn5(data, report)
                surfaces = validate_meshes(nodes, materials, report, args)
                validate_markers(nodes, surfaces, report, args)
        except FormatError as exc:
            report.issue('error', 'KN5_FORMAT', 'binary parser', str(exc))
    errors = sum(i['level'] == 'error' for i in report.issues)
    warnings = sum(i['level'] == 'warning' for i in report.issues)
    passed = errors == 0 and (not args.strict or warnings == 0)
    code = 2 if input_error else (0 if passed else 1)
    payload = dict(work='Turing', passed=passed, exit_code=code, errors=errors,
                   warnings=warnings, stats=report.stats, spawns=report.spawns, issues=report.issues)
    if args.json:
        print(json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False))
    else:
        print(f'Turing | KN5 v6 | {"PASS" if passed else "FAIL"}')
        for key, value in report.stats.items():
            if key != 'dds':
                print(f'  {key}: {value}')
        for item in report.spawns:
            ground = ', '.join(f'{h["mesh"]}#{h["triangle"]}' for h in item['hits']) or 'NO GROUND'
            gap = f'{item["gap_m"]:.4f} m' if 'gap_m' in item else 'n/a'
            print(f'  {item["name"]}: xyz={item["position"]}; {ground}; gap={gap}')
        for issue in report.issues:
            print(f'{issue["level"].upper()} [{issue["code"]}] {issue["where"]}: {issue["message"]}')
        print(f'Result: {errors} error(s), {warnings} warning(s); exit={code}')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
