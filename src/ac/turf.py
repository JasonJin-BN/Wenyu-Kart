"""Seamless, muted olive turf albedo for Wenyu Kart.

Public API: texture('Grass' | 'Infill') -> fresh RGB PIL.Image.Image.
Grass is 1024 square at the existing 6.8 m UV period; Infill is 512 square
at the existing 1.85 m period. No UV, shader, exposure, palette or file I/O
side effects. NumPy and Pillow are already used by the existing exporter.

The texture is an albedo, not baked lighting: no highlights, black AO seams,
normal-map shading or sharpening. Random Fourier bands and all strokes wrap
on a torus, including supersampled strokes that cross either tile boundary.
Keep the exporter's stable/float-average mip path when encoding to DDS.
Run this file directly for deterministic, seam, colour and mip regression tests.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time

import numpy as np
from PIL import Image, ImageDraw

__all__ = ["texture"]

_SPECS = {
    "Grass": dict(size=1024, metres=6.8, seed=815209, target=(88, 99, 73),
                  dry=0.45, soil=0.38, blades_per_m2=2600),
    "Infill": dict(size=512, metres=1.85, seed=815717, target=(88, 95, 72),
                   dry=0.55, soil=0.60, blades_per_m2=2300),
}


def _band(rng, size, low, high):
    """Isotropic periodic random field; no resized lattice or dominant DC modes."""
    spectrum = np.fft.rfft2(rng.normal(size=(size, size)).astype(np.float32))
    y = np.fft.fftfreq(size)[:, None] * size
    x = np.fft.rfftfreq(size)[None, :] * size
    radius = np.hypot(x, y)
    envelope = np.exp(-0.5 * (radius / high) ** 2)
    envelope *= 1.0 - np.exp(-0.5 * (radius / low) ** 4)
    envelope[0, 0] = 0
    field = np.fft.irfft2(spectrum * envelope, s=(size, size)).astype(np.float32)
    field -= field.mean()
    field /= max(float(field.std()), 1e-8)
    return field


def _smooth(field, low, high):
    t = np.clip((field - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _mix(rgb, colour, amount):
    return rgb * (1 - amount[..., None]) + np.asarray(colour) * amount[..., None]


def _stroke(draw, points, colour, width, size, scale=2):
    """Draw the identical primitive on every intersecting torus neighbour."""
    xs, ys = zip(*points)
    margin = width / scale + 1
    shifts_x = [0]
    shifts_y = [0]
    if min(xs) < margin:
        shifts_x.append(size)
    if max(xs) > size - margin:
        shifts_x.append(-size)
    if min(ys) < margin:
        shifts_y.append(size)
    if max(ys) > size - margin:
        shifts_y.append(-size)
    for dx in shifts_x:
        for dy in shifts_y:
            draw.line([((x + dx) * scale, (y + dy) * scale) for x, y in points],
                      fill=colour, width=width)


def texture(key):
    """Return deterministic, seamless RGB turf for exactly Grass or Infill.

    Colour targets are sRGB byte values, not linear-light material intensities.
    G-R is deliberately small (11 for Grass, 7 for Infill), with local straw
    and soil regions occasionally warmer than green. Unknown keys raise ValueError.
    The caller owns the returned image; there is no shared mutable image cache.
    """
    if not isinstance(key, str) or key not in _SPECS:
        raise ValueError("turf.texture expects 'Grass' or 'Infill'")
    spec = _SPECS[key]
    size, metres = spec["size"], spec["metres"]
    rng = np.random.default_rng(spec["seed"])
    target = np.asarray(spec["target"], dtype=np.float32)
    # Scale band wavelengths in metres, so the two existing UV periods agree.
    ratio = metres / 6.8
    fields = [_band(rng, size, max(1.2, a * ratio), max(2.0, b * ratio))
              for a, b in ((2.5, 9), (9, 30), (28, 95), (85, 250))]
    broad, patch, tuft, fine = fields
    variation = 2.0 * broad + 3.0 * patch + 1.8 * tuft + 1.2 * fine
    rgb = np.broadcast_to(target, (size, size, 3)).copy() + variation[..., None]
    # Different masks: no simple high/low green checkerboard or one giant stain.
    fresh = _smooth(0.7 * patch - 0.4 * broad + 0.3 * tuft, 0.0, 1.6) * 0.28
    straw_field = _band(rng, size, max(1.2, 6 * ratio), max(2.0, 42 * ratio))
    soil_field = _band(rng, size, max(1.2, 8 * ratio), max(2.0, 55 * ratio))
    straw = _smooth(straw_field + 0.25 * patch, 0.3, 1.8) * spec["dry"]
    soil = _smooth(soil_field - 0.2 * patch, 1.2, 2.4) * spec["soil"]
    rgb = _mix(rgb, (81, 101, 71), fresh)
    rgb = _mix(rgb, (119, 111, 81), straw)
    rgb = _mix(rgb, (72, 65, 51), soil)
    rgb += rng.normal(0, 0.9, (size, size, 1)).astype(np.float32)
    rgb += target - rgb.mean(axis=(0, 1), dtype=np.float64)
    rgb = np.clip(rgb, 35, 165)
    base = np.rint(rgb).astype(np.uint8)
    # Wrap padding gives bicubic upsampling real neighbours at the tile boundary.
    padded = Image.fromarray(np.pad(base, ((3, 3), (3, 3), (0, 0)), mode="wrap"))
    high = padded.resize(((size + 6) * 2, (size + 6) * 2), Image.Resampling.BICUBIC)
    high = high.crop((6, 6, 6 + size * 2, 6 + size * 2))
    draw = ImageDraw.Draw(high)
    count = round(metres * metres * spec["blades_per_m2"])
    positions = rng.uniform(0, size, (count, 2))
    angles = rng.uniform(0, 2 * math.pi, count)
    lengths = rng.uniform(0.016, 0.052, count) * size / metres
    curves = rng.uniform(-0.23, 0.23, count)
    kinds = rng.random(count)
    opacities = rng.uniform(0.30, 0.66, count)
    colour_jitter = rng.normal(0, 3, count)
    palettes = ((70, 88, 62), (110, 113, 80), (129, 117, 86), (63, 60, 46))
    # Random 2D directions; no aligned mowing stripes, repeated tufts or bright glints.
    for j, ((x, y), angle, length) in enumerate(zip(positions, angles, lengths)):
        ix, iy = int(x), int(y)
        dry_chance = 0.12 + 0.50 * straw[iy, ix]
        kind = 2 if kinds[j] < dry_chance else 3 if kinds[j] > 0.96 else j % 2
        leaf = np.asarray(palettes[kind]) + colour_jitter[j]
        colour = tuple(np.rint(np.clip(base[iy, ix] * (1 - opacities[j])
                                      + leaf * opacities[j], 30, 170)).astype(int))
        u, v = math.cos(angle), math.sin(angle)
        bend = curves[j] * length
        points = [(x, y), (x + u * length * 0.48 - v * bend,
                           y + v * length * 0.48 + u * bend),
                  (x + u * length, y + v * length)]
        _stroke(draw, points, colour, 1 if kinds[j] < 0.82 else 2, size)
    result = np.asarray(high.resize((size, size), Image.Resampling.BOX)).astype(np.float32)
    # Sparse dark soil crumbs, neutral rather than bright yellow speckles.
    speckle = rng.random((size, size)) < (0.009 if key == "Grass" else 0.019)
    result[speckle] = 0.72 * result[speckle] + 0.28 * np.array([69, 63, 48])
    result += target - result.mean(axis=(0, 1), dtype=np.float64)
    # Unbiased sub-byte dither avoids a coherent RGB rounding tint on flat mip levels.
    packed = np.floor(np.clip(result, 30, 170) + rng.random(result.shape)).astype(np.uint8)
    return Image.fromarray(packed)


def _metrics(image):
    a = np.asarray(image).astype(np.float64)
    hi, lo = a.max(axis=2), a.min(axis=2)
    saturation = (hi - lo) / np.maximum(hi, 1)
    luminance = a @ np.array([0.2126, 0.7152, 0.0722])
    normal_x = np.mean(np.abs(np.diff(a, axis=1)))
    normal_y = np.mean(np.abs(np.diff(a, axis=0)))
    centred = luminance - luminance.mean()
    energy = max(float(np.mean(centred ** 2)), 1e-9)
    repeats = [float(np.mean(centred * np.roll(centred, a.shape[0] // n, axis)) / energy)
               for n in (2, 4) for axis in (0, 1)]
    means = []
    mip = a
    while len(mip) > 1:
        n = len(mip) // 2
        mip = mip.reshape(n, 2, n, 2, 3).mean(axis=(1, 3))
        means.append(mip.mean(axis=(0, 1)))
    return {
        "size": list(image.size), "mode": image.mode,
        "mean_rgb": a.mean(axis=(0, 1)).round(3).tolist(),
        "rgb_p05_p95": np.percentile(a, [5, 95], axis=(0, 1)).round(1).tolist(),
        "mean_G_minus_R": float((a[:, :, 1] - a[:, :, 0]).mean()),
        "G_minus_R_p95": float(np.percentile(a[:, :, 1] - a[:, :, 0], 95)),
        "HSV_saturation_mean": float(saturation.mean()),
        "HSV_saturation_p95": float(np.percentile(saturation, 95)),
        "luminance_std": float(luminance.std()),
        "wrap_seam_over_interior_x": float(np.mean(np.abs(a[:, 0] - a[:, -1])) / normal_x),
        "wrap_seam_over_interior_y": float(np.mean(np.abs(a[0] - a[-1])) / normal_y),
        "max_quarter_half_tile_correlation": max(repeats),
        "max_float_mip_mean_drift": float(np.max(np.abs(np.asarray(means) - a.mean(axis=(0, 1))))),
        "sha256_rgb": hashlib.sha256(image.tobytes()).hexdigest(),
    }


def _self_test():
    python_random_state = random.getstate()
    numpy_random_state = np.random.get_state()
    report = {}
    for key in _SPECS:
        started = time.perf_counter()
        image = texture(key)
        assert isinstance(image, Image.Image) and image.mode == "RGB"
        assert image.size == (_SPECS[key]["size"],) * 2
        assert image.tobytes() == texture(key).tobytes(), "Not deterministic"
        m = _metrics(image)
        assert abs(m["mean_G_minus_R"] - (11 if key == "Grass" else 7)) < 0.1
        assert m["G_minus_R_p95"] < 25
        assert m["HSV_saturation_mean"] < 0.35 and m["HSV_saturation_p95"] < 0.42
        assert m["wrap_seam_over_interior_x"] < 1.4
        assert m["wrap_seam_over_interior_y"] < 1.4
        assert m["max_quarter_half_tile_correlation"] < 0.25
        assert m["max_float_mip_mean_drift"] < 0.02
        m["two_generations_seconds"] = round(time.perf_counter() - started, 3)
        report[key] = m
    for invalid in ("Asphalt", "grass", "", None, []):
        try:
            texture(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid key was accepted")
    assert random.getstate() == python_random_state
    current = np.random.get_state()
    assert current[0] == numpy_random_state[0]
    assert np.array_equal(current[1], numpy_random_state[1])
    assert current[2:] == numpy_random_state[2:]
    print(json.dumps({"status": "PASS", "textures": report}, indent=2))


if __name__ == "__main__":
    _self_test()
