"""Rebuild the profile banner: python bloom.py (NumPy and OpenCV 4.12+).

The input is a turntable animation. Each silhouette tells us where the
flower cannot be. What survives all views is a visual hull, not the original
mesh: a dent that never changes an outline is invisible to this method.
"""

from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
X, Y, Z = 115, 215, 55  # Half-extents of the crop, in voxels.


def carve(frames):
    """Intersect the silhouettes' viewing cones, one depth slice at a time."""
    center = (frames[0].shape[0] - 1) / 2
    f = (center + 0.5) / np.tan(np.deg2rad(55 / 2))  # Approximate field of view.
    camera = np.array([[f, 0, center], [0, f, center], [0, 0, 1]])
    distance = f / 2  # One voxel spans two pixels at the rotation axis.
    hull = np.ones((2 * Z + 1, 2 * Y + 1, 2 * X + 1), np.uint8)
    for step, frame in enumerate(frames):
        mask = (frame[..., 3] > 128).astype(np.uint8)
        angle = 2 * np.pi * step / len(frames)
        c, s = np.cos(angle), np.sin(angle)
        for z, layer in enumerate(hull, start=-Z):
            # Map each voxel in this plane to its pixel in the current view.
            plane = [[c, 0, z * s - X * c],
                     [0, 1, -Y],
                     [s, 0, distance - z * c - X * s]]
            layer &= cv.warpPerspective(
                mask, camera @ plane, layer.shape[::-1],
                flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP,
            )
    z, y, x = np.nonzero(hull)
    return x - X, y, z - Z


def project(points, degrees):
    """Orthographic view. Keep the nearest voxel at each pixel."""
    x, y, z = points
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    columns = np.rint(X + x * c + z * s).astype(int)
    depth = np.full((2 * Y + 1, 2 * X + 1), -np.inf, np.float32)
    np.maximum.at(depth, (y, columns), z * c - x * s)
    return depth


def blur(image, sigma):
    return cv.GaussianBlur(image, (0, 0), sigma)


def shade(depth, view, rng):
    """Relight the recovered surface. The finishes and colors are illustrative."""
    mask = np.isfinite(depth).astype(np.float32)
    height = blur(np.where(mask, depth, 0), 2.3) / np.maximum(blur(mask, 2.3), 1e-6)
    dy, dx = np.gradient(height)

    # Reflect the viewing direction about the normal (-dx, -dy, 1).
    scale = 2 / (1 + dx**2 + dy**2)
    x, y, z = -dx * scale, -dy * scale, scale - 1
    light = 0.28 - 0.09 * x - 0.16 * y + 0.13 * (1 - z)
    light += 0.52 * np.exp(-((y - 0.28 * x + 0.50) / 0.39)**2)
    light += 0.56 * np.exp(-((x + 0.61 + 0.15 * y) / 0.23)**2) * np.clip(z + 0.75, 0, 1)
    light += 0.52 * np.exp(-((y + 0.32 * x - 0.75) / 0.20)**2)
    light += 0.50 * np.exp(-((x - 0.93) / 0.18)**2)
    light -= 0.13 * np.exp(-((y - 0.22 * x - 0.03) / 0.20)**2)
    light += rng.normal(0, 0.026, depth.shape)

    alpha = blur(mask, 0.7)
    rim = alpha - cv.erode(alpha, None)
    value = np.clip(0.72 * light + 1.18 * rim, 0.04, 1.2)[..., None]
    rgb = value * [240, 243, 250]
    row, col = np.indices(depth.shape)
    if view == 0:
        core = np.hypot(col - X, row - 111) < 41
        regions = np.select([core, row < 210, row > 365], [0, 1, 2], 3)
        paint = np.array([[233, 89, 9], [255, 187, 15], [255, 99, 18], [151, 202, 53]])
        rgb = paint[regions] * (value**0.8 + 0.21) + 155 * np.maximum(value - 0.86, 0)
    elif abs(view) == 2:
        lines = np.exp(-4 * np.sin((row - 0.41 * height) * np.pi / 6)**2)
        rgb = rgb * (0.12 + 1.42 * lines[..., None]) + 215 * rim[..., None]
    return np.clip(rgb, 0, 255), alpha[..., None]


def banner(points):
    rng = np.random.default_rng(42)
    y, x = np.indices((524, 2200), dtype=np.float32)
    backdrop = 4 + 16 * np.exp(-((x / 2200 - 0.5) * 3)**2 - ((y / 524 - 0.4) * 1.85)**2)
    backdrop += rng.normal(0, 1.5, x.shape)
    canvas = backdrop[..., None] * np.array([0.94, 0.97, 1.01])
    for x in range(30, 2170, 12):
        cv.line(canvas, (x, 157), (x + 3, 157), (52, 53, 54))
    for view in range(-2, 3):
        center = 1100 + 407 * view
        cv.circle(canvas, (center, 157), 123, (55, 55, 53))
        for x in (center - 143, center + 143):
            cv.drawMarker(canvas, (x, 157), (137, 136, 131), markerSize=15)
        rgb, alpha = shade(project(points, view * 29), view, rng)
        tile = canvas[46:46 + rgb.shape[0], center - X:center + X + 1]
        tile[:] = tile * (1 - alpha) + rgb * alpha
    return np.clip(canvas, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    ok, animation = cv.imreadanimation(str(ROOT / "flowerAsset.webp"))
    if not ok:
        raise RuntimeError("Could not decode the animated WebP. Check OpenCV's WebP support.")
    image = banner(carve(animation.frames))
    if not cv.imwrite(str(ROOT / "bloom.webp"), image[..., ::-1], [cv.IMWRITE_WEBP_QUALITY, 94]):
        raise OSError("Could not write bloom.webp")
