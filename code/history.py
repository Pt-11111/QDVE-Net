"""Causal reconstruction of point measurements and the 340 fields used in the study."""
import numpy as np
import pandas as pd

from inputs import COLUMNS, config

SETTINGS = config("processing")
ZONE = SETTINGS["timezone"]
VARIABLES = tuple(SETTINGS["ranges"])
POINT_COLUMNS = [f"{name}_p{point}" for name in VARIABLES for point in (1, 2)]


def local_time(t):
    t = pd.Timestamp(t)
    return t.tz_localize(ZONE) if t.tz is None else t.tz_convert(ZONE)


def observations(frame):
    """Use one shelter per frame. A duplicate conflict invalidates only its own field."""
    data = frame[POINT_COLUMNS].copy().apply(pd.to_numeric, errors="coerce")
    if not isinstance(data.index, pd.DatetimeIndex) or data.empty or data.index.hasnans:
        raise ValueError("Supply a nonempty DatetimeIndex with valid recording times")
    idx = data.index
    data.index = idx.tz_localize(ZONE) if idx.tz is None else idx.tz_convert(ZONE)
    data.sort_index(inplace=True)
    if data.index.has_duplicates:
        grouped = data.groupby(level=0)
        data = grouped.first().mask(grouped.nunique(dropna=False) > 1)
    return data.astype(float)


def _regularize(series, variable, shelter, point, grid, cfg):
    lo, hi, threshold = cfg["ranges"][variable]
    x = series.where(series.between(lo, hi))
    for rule in cfg.get("faults", []):
        if (shelter, point, variable) != (rule["greenhouse"], rule["point"], rule["variable"]):
            continue
        start = local_time(rule["start"])
        bad = x.index >= start if rule["start_inclusive"] else x.index > start
        if rule["end"]:
            bad &= x.index <= local_time(rule["end"])
        x = x.mask(bad)
    if threshold is not None:
        ref = x.rolling(f"{cfg['reference_minutes']}min", closed="left", min_periods=2).median()
        x = x.mask((x - ref).abs() > threshold)
    return x.groupby(x.index.ceil(f"{cfg['grid_seconds']}s")).mean().reindex(grid)


def _bins(x):
    return x.resample("h", closed="right", label="right")


def _hour_mean(x, cfg):
    groups = _bins(x)
    valid = groups.count() / (3600 / cfg["grid_seconds"]) >= cfg["min_hour_coverage"]
    return groups.mean().where(valid)


def _reconstruct(x, donor, variable, cfg):
    """Carry forward short gaps, then calibrate against observed values at the other point."""
    limit = cfg["short_gap_minutes"] * 60 // cfg["grid_seconds"]
    filled = x.ffill(limit=limit) if limit else x.copy()
    target = _hour_mean(x, cfg)
    source = _hour_mean(donor, cfg)
    paired = pd.concat([source, target], axis=1).dropna()
    low, high, _ = cfg["ranges"][variable]
    previous, calibration = -1, None
    for day in x.index.normalize().unique():
        n = paired.index.searchsorted(day)  # strictly earlier than local midnight
        if n != previous and n >= cfg["min_calibration_hours"]:
            history = paired.iloc[:n]
            if history.index.normalize().nunique() >= cfg["min_calibration_dates"]:
                a, b = history.to_numpy(dtype=float).T
                scale, center = a.std(), a.mean()
                if scale > 1e-8:
                    design = np.column_stack([np.ones(n), (a - center) / scale])
                    beta, _, rank, _ = np.linalg.lstsq(design, b, rcond=None)
                    if rank == 2:
                        calibration = (center, scale, beta)
            previous = n
        if calibration is None:
            continue
        center, scale, beta = calibration
        left, right = x.index.searchsorted([day, day + pd.Timedelta(days=1)])
        src = donor.iloc[left:right]
        predicted = beta[0] + (src - center) / scale * beta[1]
        use = filled.iloc[left:right].isna() & predicted.between(low, high)
        filled.loc[src.index[use]] = predicted[use]
    return filled


def hourly(frame, shelter, start=None, cfg=SETTINGS):
    """Input is a cleaned-up time index from observations(), optionally masked by RFA."""
    step = cfg["grid_seconds"]
    first = frame.index.min().floor("D")
    if start is not None:
        first = min(first, local_time(start).floor("D"))
    grid = pd.date_range(first, frame.index.max().floor(f"{step}s"), freq=f"{step}s")
    slots = 3600 / step
    result = {}
    for name in VARIABLES:
        obs = [_regularize(frame[f"{name}_p{i}"], name, shelter, i, grid, cfg) for i in (1, 2)]
        points = [_reconstruct(obs[i], obs[1-i], name, cfg) for i in (0, 1)]
        observed = pd.concat(obs, axis=1).mean(axis=1)
        values = pd.concat(points, axis=1).mean(axis=1)
        imputed = (obs[0].isna() & points[0].notna()) | (obs[1].isna() & points[1].notna())
        h = _bins(values)
        coverage = h.count() / slots
        valid = coverage >= cfg["min_hour_coverage"]
        std = [_bins(v).std().where(_bins(v).count() / slots >= cfg["min_hour_coverage"])
               for v in points]
        fields = dict(mean=h.mean().where(valid), partial_mean=h.mean(),
                      min=h.min().where(valid), max=h.max().where(valid), std=h.std().where(valid),
                      coverage=coverage, observed_coverage=_bins(observed).count() / slots,
                      imputed_fraction=_bins(imputed).mean(), mean_point_temporal_std=(std[0]+std[1])/2)
        result.update({f"{name}_{key}": value for key, value in fields.items()})
    return pd.DataFrame(result)


def compute(h, cfg=SETTINGS):
    """Hourly, trailing, thermal, chilling and light terms in the original column order."""
    mid = h.index - pd.Timedelta(minutes=30)
    decl = .409 * np.sin(2 * np.pi * (mid.dayofyear.to_numpy() - 81) / 365)
    lat = np.deg2rad(cfg["latitude"])
    daylight = 24 / np.pi * np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1, 1))
    solar_hour = mid.hour.to_numpy() + .5 + (cfg["longitude"] - 120) / 15
    day = pd.Series(np.abs(solar_hour - 12) < daylight / 2, index=h.index)
    t, light = h.air_temp_mean, h.illuminance_mean
    gdd = (t - cfg["gdd_base"]).clip(lower=0) / 24
    active = t.where(t > cfg["gdd_base"], 0).where(t.notna()) / 24
    chill = ((t > 0) & (t <= 7.2)).astype(float).where(t.notna())
    utah = pd.Series(np.select([t < 1.4, t <= 2.4, t <= 9.1, t <= 12.4, t <= 15.9, t <= 18],
                               [0, .5, 1, .5, 0, -.5], default=-1), index=t.index).where(t.notna())
    fields = dict(gdd_hourly=gdd, active_gdd_hourly=active, chill_0_7p2_hourly=chill,
                  utah_hourly=utah, photo_thermal_lux_proxy=t * light,
                  photo_co2_lux_proxy=h.co2_mean * light)
    for days in cfg["rolling_days"]:
        n = 24 * days
        window = f"{n}h"
        for var in VARIABLES:
            x = h[var + "_mean"]
            fields[f"{var}_mean_{days}d_partial"] = x.rolling(window, min_periods=1).mean()
            cov = x.notna().astype(float).rolling(window).sum() / n
            fields[f"{var}_coverage_{days}d"] = cov
            fields[f"{var}_complete_{days}d"] = cov.ge(1 - 1e-9)
            for prefix in ("", "observed_"):
                cover = h[f"{var}_{prefix}coverage"]
                fields[f"{var}_{prefix}slot_coverage_{days}d"] = cover.rolling(window).sum() / n
            for period, mask in (("day", day), ("night", ~day)):
                fields[f"{var}_{period}_mean_{days}d_partial"] = x.where(mask).rolling(window).mean()
                expected = mask.astype(float).rolling(window).sum()
                valid = (x.notna() & mask).astype(float).rolling(window).sum()
                fields[f"{var}_{period}_coverage_{days}d"] = valid / expected.replace(0, np.nan)
        fields[f"gdd_{days}d_partial"] = gdd.rolling(window).sum()
        fields[f"active_gdd_{days}d_partial"] = active.rolling(window).sum()
    fields["illuminance_integral_24h_lux_h_partial"] = light.rolling("24h").sum()
    fields["illuminance_integral_24h_coverage"] = light.notna().astype(float).rolling("24h").sum()/24

    def boundary(year, month):
        return pd.DatetimeIndex([pd.Timestamp(year=int(y), month=month, day=1, tz=ZONE) for y in year])

    season = (mid.month >= 4) & (mid.month < 11)
    start, end = boundary(mid.year, 4), boundary(mid.year, 11)
    expected = np.maximum(0, (np.minimum(h.index.asi8, end.asi8) - start.asi8) / 3.6e12)
    count = (t.notna() & season).astype(float).groupby(mid.year).cumsum()
    fields["season_gdd_partial"] = gdd.where(season).fillna(0).groupby(mid.year).cumsum().where(count > 0)
    fields["season_gdd_coverage"] = count / np.where(expected > 0, expected, np.nan)
    year = np.where(mid.month >= 11, mid.year, mid.year - 1)
    count = t.notna().astype(float).groupby(year).cumsum()
    for name, term in (("chill_0_7p2", chill), ("utah", utah)):
        fields[f"cumulative_{name}_partial"] = term.fillna(0).groupby(year).cumsum().where(count > 0)
    fields["chill_coverage"] = count / ((h.index - boundary(year, 11)).total_seconds() / 3600)
    return pd.concat([h, pd.DataFrame(fields, index=h.index)], axis=1)[COLUMNS].astype(float)
