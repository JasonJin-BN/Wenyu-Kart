"""World-scale worn kerb albedo for Wenyu 0.3.3; no geometry or file I/O.

texture(key) -> fresh 1024-square RGB PIL image for KerbRed/KerbWhite and
ScuffRed/ScuffWhite. One repeat is 3.70 m (3.61 mm/texel). export.py alone
sets this world-space UV period. All four maps share the same periodic wear
field so concrete pores and broken casting joints line up across red/white
material boundaries. There is no directional lighting, tyre line or skid mark.

Integer channel sums exactly retain the approved 0.3.0 means. No shader,
roughness, reflection, normals, physical geometry or global random state changes.
Run this file directly for deterministic/mean/seam/range tests; no files written.
"""
from functools import lru_cache
import hashlib
import json
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

__all__ = ['texture', 'PERIOD_METRES', 'SIZE']
PERIOD_METRES = 3.70
SIZE = 1024
# Exact 256-square mip-0 RGB sums in approved Wenyu_Kart_0.3.0.zip.
_REFERENCE_SUMS = {
    'KerbRed': (7759170, 2724942, 2266606),
    'KerbWhite': (8567430, 8301494, 7706917),
    'ScuffRed': (6534222, 2501318, 2118987),
    'ScuffWhite': (7504069, 7299071, 6826508),
}
_LIMITS = {
    'KerbRed': (146, 104, 96), 'KerbWhite': (153, 149, 140),
    'ScuffRed': (125, 99, 91), 'ScuffWhite': (137, 133, 126),
}


def _field(rng, low, high):
    """Periodic isotropic band, no interpolated square-lattice pattern."""
    spectrum = np.fft.rfft2(rng.normal(size=(SIZE, SIZE)).astype(np.float32))
    y = np.fft.fftfreq(SIZE)[:, None] * SIZE
    x = np.fft.rfftfreq(SIZE)[None, :] * SIZE
    radius = np.hypot(x, y)
    envelope = np.exp(-.5 * (radius / high) ** 2)
    envelope *= 1 - np.exp(-.5 * (radius / low) ** 4)
    envelope[0, 0] = 0
    field = np.fft.irfft2(spectrum * envelope, s=(SIZE, SIZE)).astype(np.float32)
    field -= field.mean()
    field /= max(float(field.std()), 1e-8)
    return field


def _polygon_wrapped(draw, points, value, size):
    xs, ys = zip(*points)
    sx = [0] + ([size] if min(xs) < 0 else []) + ([-size] if max(xs) >= size else [])
    sy = [0] + ([size] if min(ys) < 0 else []) + ([-size] if max(ys) >= size else [])
    for dx in sx:
        for dy in sy:
            draw.polygon([(x + dx, y + dy) for x, y in points], fill=value)


def _wrapped_filter(image, filter_, pad=8):
    a = np.asarray(image)
    p = Image.fromarray(np.pad(a, pad, mode='wrap'))
    return p.filter(filter_).crop((pad, pad, pad + SIZE, pad + SIZE))


@lru_cache(maxsize=1)
def _fields():
    rng = np.random.default_rng(331031)
    cloud = _field(rng, 1.8, 7.)
    grain = _field(rng, 65., 340.)
    # 6-80 mm irregular paint chips, with dense sub-mm/one-texel flecking.
    # The 2x mask resolves their irregular boundaries without hard square dots.
    ss = 2
    mask = Image.new('L', (SIZE * ss, SIZE * ss), 0)
    draw = ImageDraw.Draw(mask)
    for _ in range(850):
        cx, cy = rng.uniform(0, SIZE * ss, 2)
        # Wear gathers into weathered patches rather than a uniform sprinkle.
        local = float(cloud[int(cy / ss) % SIZE, int(cx / ss) % SIZE])
        if rng.random() > .25 + .65 / (1 + math.exp(-local * 1.6)):
            continue
        radius_m = float(np.clip(rng.lognormal(math.log(.012), .60), .003, .045))
        radius = radius_m * SIZE * ss / PERIOD_METRES
        count = int(rng.integers(6, 11));phase = rng.uniform(0, 2 * math.pi)
        points = []
        for j in range(count):
            theta = phase + (j + rng.uniform(-.22, .22)) * 2 * math.pi / count
            r = radius * rng.uniform(.58, 1.14)
            points.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))
        _polygon_wrapped(draw, points, int(rng.integers(175, 256)), SIZE * ss)
    mask = mask.resize((SIZE, SIZE), Image.Resampling.BOX)
    chips = np.asarray(_wrapped_filter(mask, ImageFilter.GaussianBlur(.35)), dtype=np.float32) / 255
    worn = np.asarray(_wrapped_filter(mask, ImageFilter.MaxFilter(3)), dtype=np.float32) / 255
    # Sparse small concrete voids are pigmentation, not painted-on shadows.
    pores = np.maximum(-grain - 1.10, 0) * .85
    # Irregular finite casting sections: partial toroidal Voronoi boundaries,
    # 3-7 mm wide. No regular transverse ladder or long racing-line strokes.
    q = (np.arange(SIZE, dtype=np.float32) + .5) * PERIOD_METRES / SIZE
    first = np.full((SIZE, SIZE), np.inf, np.float32)
    second = first.copy()
    first_id = np.zeros((SIZE, SIZE), np.int16)
    second_id = first_id.copy()
    seeds = rng.uniform(0, PERIOD_METRES, (12, 2))
    for i, (x, y) in enumerate(seeds):
        dx = (q - x + PERIOD_METRES / 2) % PERIOD_METRES - PERIOD_METRES / 2
        dy = (q - y + PERIOD_METRES / 2) % PERIOD_METRES - PERIOD_METRES / 2
        distance = np.hypot(dx[None, :], dy[:, None]).astype(np.float32)
        closer = distance < first
        middle = (~closer) & (distance < second)
        second[closer] = first[closer];second_id[closer] = first_id[closer]
        second[middle] = distance[middle];second_id[middle] = i
        first[closer] = distance[closer];first_id[closer] = i
    gap = second - first
    width = np.clip(.0045 + .0013 * cloud, .003, .007)
    seam = np.clip(1 - gap / (width * 2), 0, 1)
    seam = seam * seam * (3 - 2 * seam)
    # A symmetric seed-pair hash keeps ~half of the segment boundaries; the
    # same edge is never drawn on only one side of a toroidal pair.
    a = np.minimum(first_id, second_id);b = np.maximum(first_id, second_id)
    seam *= ((a * 17 + b * 31 + 9) % 7 < 4)
    # Shared fields are read-only; callers receive independent RGB images.
    result = (cloud, grain, chips, worn, pores, seam)
    for field in result:field.setflags(write=False)
    return result


def _retain_mean(rgb, key):
    """Keep the precise approved per-channel mean after 8-bit quantization."""
    target = np.asarray(_REFERENCE_SUMS[key], dtype=np.float64) / (256 * 256)
    limit = np.asarray(_LIMITS[key], dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.float32)
    for _ in range(5):
        rgb += (target - rgb.mean(axis=(0, 1), dtype=np.float64)).astype(np.float32)
        np.clip(rgb, 12, limit, out=rgb)
    quantized = np.rint(rgb).astype(np.uint8)
    # 1024^2 / 256^2 = 16, so the exact mean has an integer target sum.
    target_sum = np.asarray(_REFERENCE_SUMS[key], dtype=np.int64) * 16
    for c in range(3):
        values = quantized[:, :, c].copy().reshape(-1)
        delta = int(target_sum[c] - values.sum(dtype=np.int64))
        if not delta:continue
        sign = 1 if delta > 0 else -1
        eligible = np.flatnonzero(values < limit[c] if sign > 0 else values > 12)
        count = abs(delta)
        if count > len(eligible):raise ValueError('Kerb mean cannot fit highlight limits')
        residual = rgb[:, :, c].ravel()[eligible] - values[eligible]
        rank = -residual if sign > 0 else residual
        chosen = eligible[np.argpartition(rank, count - 1)[:count]]
        values[chosen] = (values[chosen].astype(np.int16) + sign).astype(np.uint8)
        quantized[:, :, c] = values.reshape(SIZE, SIZE)
    return Image.fromarray(quantized)


def texture(key):
    """Fresh RGB image; no changes to geometry, shader, palette or random state."""
    if not isinstance(key, str) or key not in _REFERENCE_SUMS:
        raise ValueError('Kerb texture key must be KerbRed/White or ScuffRed/White')
    cloud, grain, chips, worn, pores, seam = _fields()
    target = np.asarray(_REFERENCE_SUMS[key], dtype=np.float32) / (256 * 256)
    scuffed = key.startswith('Scuff')
    exposed = worn * .80 if scuffed else chips * .91
    paint = target + cloud[:, :, None] * 1.8 + grain[:, :, None] * 1.7
    # Neutral old concrete inside chips; no bright white exposed substrate.
    concrete = np.array([91., 88., 81.]) + grain[:, :, None] * 3.1
    rgb = paint * (1 - exposed[:, :, None]) + concrete * exposed[:, :, None]
    rgb -= pores[:, :, None] * (1.5 + exposed[:, :, None] * 2.8)
    rgb -= seam[:, :, None] * (8.5 if scuffed else 7.)
    return _retain_mean(rgb, key)


def _self_test():
    import random
    state = random.getstate();np_state = np.random.get_state()
    result = {}
    for key, sums in _REFERENCE_SUMS.items():
        image = texture(key);a = np.asarray(image)
        assert image.mode == 'RGB' and image.size == (SIZE, SIZE)
        assert np.array_equal(a.sum((0, 1), dtype=np.int64), np.asarray(sums) * 16)
        assert hashlib.sha256(image.tobytes()).digest() == hashlib.sha256(texture(key).tobytes()).digest()
        assert a.max() <= max(_LIMITS[key]) and a.min() >= 12
        seam = []
        for axis in (0, 1):
            edge = np.abs(np.take(a, 0, axis=axis).astype(float) - np.take(a, -1, axis=axis))
            if axis == 0:interior = np.abs(a[1::32].astype(float) - a[::32]).mean()
            else:interior = np.abs(a[:, 1::32].astype(float) - a[:, ::32]).mean()
            ratio = float(edge.mean() / max(interior, .001));assert ratio < 1.65, (key, axis, ratio)
            seam.append(round(ratio, 4))
        p = a.astype(float)
        peak = p.max(axis=(0, 1))
        assert max(float((p[:, :, i] == peak[i]).mean()) for i in range(3)) < .005
        result[key] = dict(mean=p.mean((0, 1)).tolist(), maximum=peak.tolist(),
                           seam_over_interior=seam, sha256=hashlib.sha256(image.tobytes()).hexdigest())
    for bad in ('Asphalt', 'Grass', '', None, []):
        try:texture(bad)
        except ValueError:pass
        else:raise AssertionError('Invalid key accepted')
    assert random.getstate() == state
    current = np.random.get_state()
    assert current[0] == np_state[0] and np.array_equal(current[1], np_state[1]) and current[2:] == np_state[2:]
    print(json.dumps(dict(status='PASS', period_metres=PERIOD_METRES, size=SIZE, textures=result, files_written=0), indent=2))


if __name__ == '__main__':
    _self_test()
