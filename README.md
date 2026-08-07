# geokalman

Kalman filtering and smoothing for geospatial trajectory data sampled at
irregular time intervals.

Each posit is a latitude, longitude, timestamp, and an error ellipse
(semi-major/semi-minor axes in meters, orientation as a bearing). `geokalman`
projects the track onto a local tangent plane, runs a constant-velocity Kalman
filter and RTS smoother whose process noise is exact for arbitrary time gaps,
and hands back smoothed positions with their own error ellipses.

Dependencies: **numpy only**. Polars support is an optional extra.

```bash
pip install geokalman           # numpy only
pip install geokalman[polars]   # adds DataFrame conversion
```

## Usage

```python
import geokalman as gk

track = gk.Track(
    lat=lat, lon=lon, time=time,
    semi_major=semi_major,      # meters
    semi_minor=semi_minor,      # meters
    orientation=orientation,    # degrees clockwise from North
    confidence=0.95,            # axes describe a 95% ellipse
)

est = gk.GeoKalman(q=0.1)     # tuning lives on the estimator, set once
res = est.smooth(track)

res.lat, res.lon                                   # smoothed position
res.semi_major, res.semi_minor, res.orientation    # posterior ellipse, same convention
res.speed, res.course                              # m/s, degrees clockwise from North
```

From a polars DataFrame, and back:

```python
track = gk.Track.from_polars(df, lat="lat", lon="lon", time="ts")
out = gk.GeoKalman(q=0.1).smooth(track).to_polars()
```

### Resampling to arbitrary times

Pass `at=` to evaluate the trajectory at times you choose:

```python
grid = np.arange(t0, t1, 60.0)
res = est.smooth(track, at=grid)
```

These are not interpolated between neighboring estimates. Query times are
merged into the filter's time grid as measurement-free steps, so you get the
exact posterior mean *and* covariance at each instant — uncertainty correctly
balloons in the middle of a data gap and collapses near real observations.

### Causal filtering

`est.filter(track)` takes the same arguments but uses only measurements up to
each estimate's own time. Use it when simulating real-time behavior; otherwise
`smooth` is strictly better.

## Conventions

| Quantity | Convention |
| --- | --- |
| Position | WGS84 lat/lon in degrees |
| Time | numeric seconds or numpy `datetime64` (any unit; results come back in the same one) |
| Ellipse axes | meters |
| `orientation` | bearing of the semi-major axis, degrees clockwise from North |
| `confidence` | confidence level of the axes; `0.95` default, or `"sigma"` if already 1-sigma |
| `course` | degrees clockwise from North |

## Choosing `q`

`q` is the acceleration power spectral density in m²/s³ — the single tuning
knob, and roughly the square of the typical unmodeled acceleration. Larger `q`
trusts the measurements and tracks maneuvers; smaller `q` trusts the
constant-velocity model and produces straighter, smoother output.

| Motion | Rough starting point |
| --- | --- |
| Vessel, aircraft in cruise | 0.01 – 0.1 |
| Pedestrian | 0.1 – 1 |
| Road vehicle | 1 – 5 |

`Result.loglik` is the forward-pass log-likelihood, so you can sweep `q` and
pick the maximum if you would rather not guess:

```python
qs = np.logspace(-4, 1, 40)
best = qs[np.argmax([gk.GeoKalman(q=q).filter(track).loglik for q in qs])]
```

## Outlier rejection

`GeoKalman(gate=...)` sets a chi-square threshold (2 dof) on a measurement's
squared Mahalanobis distance. Posits beyond it are excluded from the update and
flagged in `Result.gated`. `gate=13.8` corresponds to p = 0.999.

## Estimator options

| Option | Default | Meaning |
| --- | --- | --- |
| `q` | `1.0` | acceleration PSD, m²/s³ — the main tuning knob |
| `gate` | `None` | chi-square outlier threshold, 2 dof |
| `initial_speed_std` | `50.0` | prior std on each velocity component, m/s |
| `initial_position_std` | `1e6` | prior std on each position component, m |

An estimator is a plain dataclass, so it is reusable across tracks and
`dataclasses.replace(est, q=0.5)` gives a variant.

## Notes on the model

- **Motion model.** Constant velocity with continuous white-noise acceleration.
  The discrete process noise is the closed-form integral over each interval, so
  irregular sampling needs no special handling.
- **Projection.** Geodetic → ECEF → local ENU tangent plane about the track's
  mean position, exactly invertible. Distortion is negligible for tracks up to
  a few hundred kilometers across; split much longer tracks into segments.
- **Numerics.** Joseph-form covariance update with explicit symmetrization,
  which matters when posits carry highly eccentric error ellipses.
- **Duplicate timestamps.** Posits sharing a timestamp are combined by
  information-weighted fusion rather than discarded.
- **Initialization.** A diffuse prior, so the first posit's covariance is used
  exactly once and contributes no double-counted information.

## Example notebook

`notebooks/trajectory_smoothing_demo.ipynb` is a quick start: it fakes a vessel
track inbound through the Golden Gate, corrupts it with realistic error
ellipses, smooths it, and compares truth, observations, and estimate on a map.

The map panels fetch basemap tiles at run time (see `notebooks/basemap.py`, a
demo helper that needs only pillow and requests), so those cells want a network
connection.

```bash
uv sync --group notebooks
uv run --group notebooks jupyter lab
```

## Development

```bash
uv sync --all-extras
uv run pytest
```
