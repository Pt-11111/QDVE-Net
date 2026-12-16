"""Raw-sensor fault augmentation. All times are local to the monitored shelter."""
import numpy as np
import pandas as pd

from history import VARIABLES, ZONE, compute, hourly, local_time, observations
from inputs import CFG, config

POINTS = {"normal": (), "point1": (1,), "point2": (2,), "both_points": (1, 2)}
EVENTS = config("interruptions")


def mask_points(frame, ends, minutes, state):
    """Hide the five variables at the selected points in each (end - duration, end]."""
    if minutes <= 0 or state not in POINTS:
        raise ValueError("Invalid duration or point set")
    data = frame.copy()
    columns = [f"{v}_p{p}" for p in POINTS[state] for v in VARIABLES]
    for end in map(local_time, ends):
        start = end - pd.Timedelta(minutes=minutes)
        selected = (data.index > start) & (data.index <= end)
        if columns:
            data.loc[selected, columns] = np.nan
    return data


def replay(frame, decisions, shelter, state, minutes=1440, ends=None, start=None):
    """Regenerate a complete history for one shelter and align it to the unchanged decisions."""
    recorded = observations(frame)
    if ends is None:
        ends = EVENTS[shelter]
    masked = mask_points(recorded, ends, minutes, state)
    times = pd.DatetimeIndex([local_time(t).floor("h") for t in decisions])
    if not len(times):
        raise ValueError("Provide at least one decision")
    start = times.min() if start is None else local_time(start)
    histories = compute(hourly(masked, shelter, start))
    return histories.reindex(times, method="ffill").to_numpy(dtype=np.float32)


def training_bank(frame, decisions, shelter, ends=None, start=None):
    """Cache [4,N,340] once. The sampling step selects an entire row from one world."""
    return np.stack([replay(frame, decisions, shelter, state, CFG["rfa_duration_minutes"],
                            ends=ends, start=start) for state in CFG["rfa_states"]])


def sample_rows(bank, rng, enabled=True):
    if bank.ndim != 3 or bank.shape[0] != 4 or bank.shape[2] != 340:
        raise ValueError("Expected normal, point 1, point 2 and both-point histories")
    if not enabled:
        return bank[0].copy()
    state = rng.choice(4, size=bank.shape[1], p=CFG["rfa_probabilities"])
    return bank[state, np.arange(bank.shape[1])]


def windows(decisions, ends, minutes):
    """Classify the last completed hour. A new interruption takes priority over recovery."""
    t = pd.DatetimeIndex([local_time(i).floor("h") for i in decisions], tz=ZONE)
    status = np.full(len(t), "unaffected", dtype=object)
    ends = sorted(map(local_time, ends))
    for end in ends:
        hours = (t - end).total_seconds() / 3600
        for lo, hi, name in [(0, 24, "recovery_0_24h"), (24, 168, "recovery_1_7d"),
                             (168, 720, "recovery_7_30d")]:
            status[(hours > lo) & (hours <= hi)] = name
    for end in ends:
        status[(t > end - pd.Timedelta(minutes=minutes)) & (t <= end)] = "interruption"
    return status
