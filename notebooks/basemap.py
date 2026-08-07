"""Minimal slippy-map basemap for a matplotlib lat/lon axis.

Demo helper for the example notebook, not part of the geokalman package. Uses
only pillow and requests (already pulled in by matplotlib and folium) so the
notebook needs no GDAL-backed dependency.

Tiles are Web Mercator while the axis is linear in latitude; over a city-scale
extent the difference is sub-meter, so the mosaic is placed by its lat/lon
bounds without reprojection.
"""

from __future__ import annotations

import io
import math

import requests
from PIL import Image

CARTO_LIGHT = "https://a.basemaps.cartocdn.com/light_all/{z}/{x}/{y}@2x.png"
ATTRIBUTION = "© OpenStreetMap contributors © CARTO"


def add_basemap(ax, zoom=14, url=CARTO_LIGHT, attribution=True, timeout=15):
    """Draw map tiles behind whatever is already plotted on ``ax``.

    The axis must be in degrees (longitude on x, latitude on y) and its limits
    must already be final. Any aspect ratio set on the axis is preserved.
    """
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    n = 2**zoom

    def to_tile(lat, lon):
        return (
            (lon + 180.0) / 360.0 * n,
            (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n,
        )

    def to_deg(xt, yt):
        return (
            math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * yt / n)))),
            xt / n * 360.0 - 180.0,
        )

    left_t, top_t = to_tile(y1, x0)
    right_t, bottom_t = to_tile(y0, x1)
    xs = range(int(left_t), int(right_t) + 1)
    ys = range(int(top_t), int(bottom_t) + 1)

    # Paste at whatever the provider returns (512 px for @2x URLs) so retina
    # tiles keep their resolution.
    mosaic = None
    for i, xt in enumerate(xs):
        for j, yt in enumerate(ys):
            resp = requests.get(
                url.format(z=zoom, x=xt, y=yt),
                headers={"User-Agent": "geokalman-example-notebook"},
                timeout=timeout,
            )
            resp.raise_for_status()
            tile = Image.open(io.BytesIO(resp.content)).convert("RGB")
            if mosaic is None:
                px = tile.size[0]
                mosaic = Image.new("RGB", (px * len(xs), px * len(ys)), "white")
            mosaic.paste(tile, (px * i, px * j))

    top, left = to_deg(xs[0], ys[0])
    bottom, right = to_deg(xs[-1] + 1, ys[-1] + 1)

    aspect = ax.get_aspect()
    ax.imshow(
        mosaic, extent=(left, right, bottom, top), aspect="auto",
        interpolation="bilinear", zorder=0,
    )
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(aspect)

    if attribution:
        ax.text(
            0.995, 0.006, ATTRIBUTION, transform=ax.transAxes, ha="right",
            va="bottom", fontsize=6.5, color="#52514e", zorder=7,
        )
