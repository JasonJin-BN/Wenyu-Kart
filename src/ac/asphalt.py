"""Wenyu 0.3 asphalt artwork; no exporter/config/file writes on import or build.

API: build() -> (albedo, normal), two fresh 4096x4096 RGB PIL images.
One repeat is 23.08 metres (5.6348 mm/texel); existing UV integration belongs
in export.py, which this module neither imports nor changes.

Colour/contrast reference is the exact Asphalt.dds RGB histogram from approved
Wenyu_Kart_0.2.4.zip (1024 square). All three channel distributions, including
the original mean, standard deviation and tails, are preserved by histogram
transport, not by brightening the base colour. Spatial arrangement is new.
Reference RGB SHA256: dff99342c5adfd6b9a3e4cd48927c64a873f93779f6b8817a5be4eac7c1816fb

Normal convention is explicit, not inferred from an importer:
R = tangent +U/right, G = bitangent +V/image-down, B = outward +Z.
N = normalize((-dh/dU, -dh/dV, 1)); a mound's upper/image-top flank has G<128,
its lower flank G>128. This is the UV/image-down (DirectX-style) green convention.
If the receiving shader uses +Y=image-up, invert G ONCE at integration.
Normal height is independent of albedo brightness; broad colour mottling does
not become a large surface wave. No baked directional lighting or road marks.

Implementation uses wrapped Pillow polygons, small Fourier fields and 128-row
NumPy batches. No full-size float RGB, full-size FFT, sort, or giant point list.
Dependencies: existing NumPy + Pillow and Python stdlib only.
Run `python asphalt.py` for in-memory colour/seam/normal/performance tests.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import time
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

__all__ = ["build"]
SIZE = 4096
PERIOD_METRES = 23.08
SEED = 300817
NORMAL_CONVENTION = "RGB: +U right, +V image-down, +Z outward; G=-dh/dV"
# Exact per-channel 256-bin uint32 histograms; no access to the release ZIP at runtime.
_REFERENCE_Z85 = (
    'c-rljzbnLH9LHbJb9dwrXW<6d#SJ$g${FZNmrUFuIie1$-z8Bj#HOwg#bUD9lvw=%Eb?O#>LR6NIURY+4gLZK-*>(G4A0a1Gdz9Xp9g+NCReTSh$0abO=49n>cY7Tt_onK0`^+qU>+Ku;C9Y1=CL#kS(ZjDtpQ8hh9OXB2yekf2Mkt2O$m(V!H$}w<=HQ4MX7M%$dRMJl=)G==Fu(6ghrRRI2D&VymNmCL}w+m$6$RKvM=y4YnaFwp5vD7gyq_239cEkKEw1bY<5E=3?Z35=0j3VdgV7IyQuKzvd1`2;mFaS=K#4JaOM638h7f%xM<d;1?}-y?em28dRifIragb0g0~FBW(>m*hNFn(K57XW%Vf&X<2PjX;XMgm_24as0WX{=Q*PvWDDOT|C5oMYfunz}Ph<%>_W'
)
_ROWS = 128
_BINS = 65536


def _reference_histograms():
    raw = zlib.decompress(base64.b85decode(_REFERENCE_Z85))
    result = np.frombuffer(raw, dtype='<u4').reshape(3, 256)
    assert np.all(result.sum(axis=1) == 1024 * 1024)
    return result


def _small_field(rng, low, high, size=512):
    """Stationary isotropic torus field, not an interpolated square noise grid."""
    spectrum = np.fft.rfft2(rng.normal(size=(size, size)))
    y = np.fft.fftfreq(size)[:, None] * size
    x = np.fft.rfftfreq(size)[None, :] * size
    radius = np.hypot(x, y)
    window = np.exp(-.5 * (radius / high) ** 2)
    window *= 1 - np.exp(-.5 * (radius / low) ** 4)
    window[0, 0] = 0
    field = np.fft.irfft2(spectrum * window, s=(size, size)).astype(np.float32)
    field -= field.mean()
    field /= field.std()
    return field


def _sample(field, start, stop):
    """Bilinear, cell-centred, genuinely wrapped field sampling in short strips."""
    n = field.shape[0]
    qx = (np.arange(SIZE, dtype=np.float32) + .5) * n / SIZE - .5
    qy = (np.arange(start, stop, dtype=np.float32) + .5) * n / SIZE - .5
    x, y = np.floor(qx).astype(np.int32), np.floor(qy).astype(np.int32)
    tx, ty = qx - x, qy - y
    lo = field[y[:, None] % n, x[None, :] % n] * (1 - tx)[None, :]
    lo += field[y[:, None] % n, (x[None, :] + 1) % n] * tx[None, :]
    hi = field[(y[:, None] + 1) % n, x[None, :] % n] * (1 - tx)[None, :]
    hi += field[(y[:, None] + 1) % n, (x[None, :] + 1) % n] * tx[None, :]
    return (lo * (1 - ty[:, None]) + hi * ty[:, None]).astype(np.float32)


def _wrapped_polygon(draw, points, value):
    xs, ys = zip(*points)
    dx = [0] + ([SIZE] if min(xs) < 0 else []) + ([-SIZE] if max(xs) >= SIZE else [])
    dy = [0] + ([SIZE] if min(ys) < 0 else []) + ([-SIZE] if max(ys) >= SIZE else [])
    for x in dx:
        for y in dy:
            draw.polygon([(a + x, b + y) for a, b in points], fill=value)


def _aggregate(rng):
    """Sub-texel fines plus randomly positioned, fractured 4-30 mm aggregate."""
    relief = Image.new('L', (SIZE, SIZE), 102)
    draw = ImageDraw.Draw(relief)
    # Random Poisson positions, not one seed per cell: no paving/grid signature.
    # 810k angular stones + 135k finer dark pores over 532.6864 square metres.
    for start in range(0, 810000, 4096):
        count = min(4096, 810000 - start)
        centres = rng.uniform(0, SIZE, (count, 2))
        radii = np.clip(rng.lognormal(.16, .43, count), .42, 2.7)
        phases = rng.uniform(0, 2 * math.pi, count)
        shape = rng.uniform(.64, 1.15, (count, 5))
        aspect = rng.uniform(.57, 1., count)
        levels = rng.integers(114, 176, count)
        # Vectorize vertex construction in small batches, not NumPy scalars per vertex.
        theta = np.arange(5) * (2 * math.pi / 5)
        u = np.cos(theta)[None, :] * radii[:, None] * shape
        v = np.sin(theta)[None, :] * radii[:, None] * shape * aspect[:, None]
        cs, sn = np.cos(phases)[:, None], np.sin(phases)[:, None]
        vertices = np.empty((count, 5, 2), dtype=np.float64)
        vertices[:, :, 0] = centres[:, :1] + cs * u - sn * v
        vertices[:, :, 1] = centres[:, 1:] + sn * u + cs * v
        for points, level, (x, y) in zip(vertices.tolist(), levels.tolist(), centres.tolist()):
            if 4 < x < SIZE - 4 and 4 < y < SIZE - 4:
                draw.polygon([tuple(p) for p in points], fill=level)
            else:
                _wrapped_polygon(draw, points, level)
    for start in range(0, 135000, 4096):
        count = min(4096, 135000 - start)
        centres = rng.uniform(0, SIZE, (count, 2))
        radii = rng.uniform(.25, .82, count)
        levels = rng.integers(62, 94, count)
        offsets = np.array([[-1., -.35], [.25, -1.], [1., .3], [-.4, 1.]])
        vertices = centres[:, None, :] + radii[:, None, None] * offsets[None, :, :]
        for points, level, (x, y) in zip(vertices.tolist(), levels.tolist(), centres.tolist()):
            if 2 < x < SIZE - 2 and 2 < y < SIZE - 2:
                draw.polygon([tuple(p) for p in points], fill=level)
            else:
                _wrapped_polygon(draw, points, level)
    # Wrapped support, so filtering does not clamp at a tile boundary.
    padded = Image.new('L', (SIZE + 8, SIZE + 8))
    padded.paste(relief, (4, 4))
    padded.paste(relief.crop((SIZE - 4, 0, SIZE, SIZE)), (0, 4))
    padded.paste(relief.crop((0, 0, 4, SIZE)), (SIZE + 4, 4))
    padded.paste(padded.crop((0, SIZE, SIZE + 8, SIZE + 4)), (0, 0))
    padded.paste(padded.crop((0, 4, SIZE + 8, 8)), (0, SIZE + 4))
    return padded.filter(ImageFilter.GaussianBlur(.40)).crop((4, 4, SIZE + 4, SIZE + 4))


def _normal_vectors(dx, dy):
    # d(height)/d(pixel) in metres; a deliberately weak 0.55 mm total height span.
    scale = (.00055 / 114.) / (PERIOD_METRES / SIZE)
    x, y = -dx * scale, -dy * scale
    z = 1. / np.sqrt(1 + x * x + y * y)
    return x * z, y * z, z


def _normal_image(relief):
    result = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    for start in range(0, SIZE, _ROWS):
        stop = min(start + _ROWS, SIZE)
        current = relief[start:stop].astype(np.float32)
        dx = (np.roll(current, -1, axis=1) - np.roll(current, 1, axis=1)) * .5
        previous = relief[(np.arange(start, stop) - 1) % SIZE].astype(np.float32)
        following = relief[(np.arange(start, stop) + 1) % SIZE].astype(np.float32)
        dy = (following - previous) * .5
        x, y, z = _normal_vectors(dx, dy)
        for channel, values in enumerate((x, y, z)):
            result[start:stop, :, channel] = np.rint((values + 1) * 127.5).astype(np.uint8)
    return Image.fromarray(result)


def _make_indices(relief, rng):
    broad = _small_field(rng, 2., 7.)
    meso = _small_field(rng, 14., 62.)
    codes = np.empty((SIZE, SIZE), dtype=np.uint16)
    histogram = np.zeros(_BINS, dtype=np.int64)
    for start in range(0, SIZE, _ROWS):
        stop = min(start + _ROWS, SIZE)
        # Most contrast is aggregate/binder/fines, not large visible tile-sized stains.
        score = (relief[start:stop].astype(np.float32) - 111.) * .034
        score += .13 * _sample(broad, start, stop)
        score += .18 * _sample(meso, start, stop)
        score += rng.normal(0, .35, score.shape).astype(np.float32)
        np.clip(score, -7.99, 7.99, out=score)
        code = np.floor((score + 8) * 4096).astype(np.uint16)
        codes[start:stop] = code
        histogram += np.bincount(code.ravel(), minlength=_BINS)
    return codes, histogram


def _transport(codes, histogram):
    reference = _reference_histograms().astype(np.float64)
    cdf = (np.cumsum(histogram) - .5 * histogram) / float(SIZE * SIZE)
    lut = np.empty((_BINS, 3), dtype=np.uint8)
    for i in range(3):
        target = np.cumsum(reference[i]) / reference[i].sum()
        lut[:, i] = np.minimum(np.searchsorted(target, cdf, side='left'), 255)
    # 16-bit rank bins constrain tiny quantization error to at most one bin's count.
    result = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    for start in range(0, SIZE, _ROWS):
        result[start:start + _ROWS] = lut[codes[start:start + _ROWS]]
    return Image.fromarray(result)


def build():
    """Return albedo, normal (RGB, 4096 square), deterministic and side-effect free.

    No files, export calls, global random-state changes or mutable image cache.
    Large arrays are L/uint16/uint8; floating processing is in 128-row strips.
    Caller should keep albedo mips mean-stable, and average+renormalize NORMAL
    vectors rather than treating the normal map as sRGB colour when making mips.
    """
    rng = np.random.default_rng(SEED)
    relief_image = _aggregate(rng)
    relief = np.asarray(relief_image)
    normal = _normal_image(relief)
    codes, histogram = _make_indices(relief, rng)
    del relief, relief_image
    albedo = _transport(codes, histogram)
    return albedo, normal


def _image_histogram(image):
    histogram = np.asarray(image.histogram(), dtype=np.int64).reshape(3, 256)
    p = histogram / histogram.sum(axis=1)[:, None]
    values = np.arange(256, dtype=np.float64)
    mean = p @ values
    std = np.sqrt(p @ (values * values) - mean * mean)
    return histogram, mean, std


def _self_test():
    started = time.perf_counter()
    albedo, normal = build()
    seconds = time.perf_counter() - started
    assert albedo.mode == normal.mode == 'RGB'
    assert albedo.size == normal.size == (SIZE, SIZE)
    histogram, mean, std = _image_histogram(albedo)
    reference = _reference_histograms().astype(np.float64)
    r = reference / reference.sum(axis=1)[:, None]
    values = np.arange(256, dtype=np.float64)
    target_mean = r @ values
    target_std = np.sqrt(r @ values ** 2 - target_mean ** 2)
    assert np.max(np.abs(mean - target_mean)) < .015, 'Mean colour changed'
    assert np.max(np.abs(std - target_std)) < .015, 'Global contrast changed'
    cdf_error = float(np.max(np.abs(np.cumsum(histogram, axis=1) / (SIZE * SIZE)
                       - np.cumsum(reference, axis=1) / (1024 * 1024))))
    assert cdf_error < .0005, 'Reference histogram shape changed'
    # Normal direction on synthetic rising/falling ramps, independent of artwork.
    x, y, z = _normal_vectors(np.array([1., -1., 0.]), np.array([0., 1., -1.]))
    assert x[0] < 0 < x[1] and y[1] < 0 < y[2] and np.all(z > 0)
    normals = np.asarray(normal)
    assert normals[:, :, 2].min() >= 254
    p = np.asarray(albedo)
    seam = {}
    for axis, edge in [(0, np.abs(p[0].astype(float) - p[-1])),
                       (1, np.abs(p[:, 0].astype(float) - p[:, -1]))]:
        # Sparse independent interior scan, avoiding an all-image float copy.
        interior = np.abs(np.diff(p[::16, ::16].astype(float), axis=axis)).mean()
        # Exact one-pixel interior reference, spread over the tile.
        if axis == 0:
            interior = np.abs(p[1::32].astype(float) - p[::32].astype(float)).mean()
        else:
            interior = np.abs(p[:, 1::32].astype(float) - p[:, ::32].astype(float)).mean()
        seam[str(axis)] = float(edge.mean() / interior)
        assert .65 < seam[str(axis)] < 1.35, 'Wrap seam unlike interior'
    # Strong axis/frequency signature would imply stripes/grid or dominant repeats.
    small = np.asarray(albedo.resize((512, 512), Image.Resampling.BOX), dtype=np.float32).mean(axis=2)
    small -= small.mean()
    energy = float(np.mean(small ** 2))
    repeat = [float(np.mean(small * np.roll(small, 512 // n, axis)) / energy)
              for n in (2, 4) for axis in (0, 1)]
    assert max(abs(x) for x in repeat) < .25
    length_error = 0.
    angles = np.zeros(91, dtype=np.int64)
    for start in range(0, SIZE, _ROWS):
        a = normals[start:start + _ROWS].astype(np.float32) / 127.5 - 1
        length_error = max(length_error, float(np.max(np.abs(np.linalg.norm(a, axis=2) - 1))))
        angle = np.degrees(np.arctan2(np.linalg.norm(a[:, :, :2], axis=2), a[:, :, 2]))
        angles += np.bincount(np.floor(angle).astype(int).ravel(), minlength=91)[:91]
    normal_seams = {}
    for axis in (0, 1):
        if axis == 0:
            edge = np.abs(normals[0].astype(float) - normals[-1]).mean()
            interior = np.abs(normals[1::32].astype(float) - normals[::32]).mean()
        else:
            edge = np.abs(normals[:, 0].astype(float) - normals[:, -1]).mean()
            interior = np.abs(normals[:, 1::32].astype(float) - normals[:, ::32]).mean()
        normal_seams[str(axis)] = float(edge / interior)
        assert .65 < normal_seams[str(axis)] < 1.35, 'Normal seam unlike interior'
    assert length_error < .005
    assert np.cumsum(angles)[5] > SIZE * SIZE * .999
    report = {
        'status': 'PASS', 'size': [SIZE, SIZE], 'period_metres': PERIOD_METRES,
        'build_seconds': round(seconds, 3),
        'reference_mean_rgb': target_mean.tolist(), 'mean_rgb': mean.tolist(),
        'reference_std_rgb': target_std.tolist(), 'std_rgb': std.tolist(),
        'max_reference_histogram_cdf_error': cdf_error,
        'normal_seam_difference_over_interior': normal_seams,
        'seam_difference_over_interior': seam,
        'quarter_half_tile_correlation': repeat,
        'normal_convention': NORMAL_CONVENTION,
        'normal_rg_range': [normals[:, :, :2].min(axis=(0, 1)).tolist(),
                            normals[:, :, :2].max(axis=(0, 1)).tolist()],
        'normal_min_z_encoded': int(normals[:, :, 2].min()),
        'normal_max_unit_length_error': length_error,
        'albedo_sha256': hashlib.sha256(albedo.tobytes()).hexdigest(),
        'normal_sha256': hashlib.sha256(normal.tobytes()).hexdigest(),
        'files_written': 0,
    }
    # Peak process working set where available (Windows, not a dependency).
    try:
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (k, ctypes.c_size_t) for k in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        counters = Counters();counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            report['test_process_peak_working_set_mib'] = round(counters.PeakWorkingSetSize / 1048576, 2)
    except (AttributeError, OSError):
        pass
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    _self_test()
