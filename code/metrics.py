"""Fixed-cohort scoring, with the original nine stage codes for all distances."""
import numpy as np
import pandas as pd

ALL_STAGES = tuple(range(9))
SHARED_YEARS = (2, 3, 4, 5, 8)


def ensemble(probabilities):
    """Average seed probabilities on aligned records. A zero row denotes abstention."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 3 or p.shape[0] == 0 or p.shape[2] != 9 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Expected finite, nonnegative [seeds, samples, 9] probabilities")
    total = p.sum(axis=2)
    available = total > 0
    if np.any(available != available[0]) or not np.allclose(total[available], 1):
        raise ValueError("Check seed alignment, availability and probability normalization")
    return np.where(available[0], p.mean(0).argmax(1), -1)


def shelter_day_weights(records):
    """One unit per shelter-day, divided equally among batches and then pairs."""
    day = ["shelter", "date"]
    pairs = records.groupby(day + ["batch_id"]).sample_id.transform("count")
    batches = records.groupby(day).batch_id.transform("nunique")
    return (1.0 / (pairs * batches)).to_numpy()


def score(truth, prediction, classes=ALL_STAGES, weights=None):
    """Report fractions. Use classes=SHARED_YEARS for the designated cross-year test lists."""
    y, pred = np.asarray(truth), np.asarray(prediction)
    if y.ndim != 1 or not len(y) or pred.shape != y.shape:
        raise ValueError("Supply aligned nonempty vectors")
    if not np.isin(y, classes).all() or not np.isin(pred, range(-1, 9)).all():
        raise ValueError("Unexpected stage code for this evaluation")
    y, pred = y.astype(int), pred.astype(int)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != y.shape or not np.isfinite(w).all() or (w < 0).any() or not w.sum():
        raise ValueError("Invalid weights")
    ok = pred >= 0
    hits = np.bincount(y[y == pred], weights=w[y == pred], minlength=9)
    support = np.bincount(y, weights=w, minlength=9)
    denom = support + np.bincount(pred[ok], weights=w[ok], minlength=9)
    f1 = np.divide(2 * hits, denom, out=np.zeros(9), where=denom > 0)
    delta = np.abs(y[ok] - pred[ok])
    cyclic = np.minimum(delta, 9 - delta)
    return {"Coverage": np.average(ok, weights=w), "Accuracy": hits.sum() / w.sum(),
            "macro-F1": f1[list(classes)].mean(), "F1": {k: f1[k] for k in classes},
            "Recall": {k: hits[k] / support[k] if support[k] else None for k in classes},
            "cMAE": np.average(cyclic, weights=w[ok]) if w[ok].sum() else None,
            "cFar": np.average(cyclic > 1, weights=w[ok]) if w[ok].sum() else None}


def summarize(split_scores):
    """Equal-weight mean and sample standard deviation of R0, R1 and R2."""
    x = np.asarray(split_scores, dtype=float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("Supply one finite value for each of R0, R1 and R2")
    return float(x.mean()), float(x.std(ddof=1))


def paired_bootstrap(records, reference, candidate, block_days=2):
    """Internal-test macro-F1 gain, candidate minus reference, as a fraction.

    Supply one row per pair with sample_id, shelter, date, batch_id and stage.
    Both prediction vectors must follow that row order. Use -1 for abstention.
    """
    if block_days not in (2, 7):
        raise ValueError("The study uses two-day or seven-day calendar blocks")
    keys = ["sample_id", "shelter", "date", "batch_id", "stage"]
    if records.empty or records[keys].isna().any().any() or records.sample_id.duplicated().any():
        raise ValueError("Supply a complete record for each distinct pair")
    dates = pd.to_datetime(records.date).dt.normalize()
    y = records.stage.to_numpy()
    w = shelter_day_weights(records.assign(date=dates))
    a = score(y, reference, weights=w)["macro-F1"]
    b = score(y, candidate, weights=w)["macro-F1"]
    result = {"dates": int(dates.nunique()), "gain": float(b - a), "interval": None}
    if result["dates"] < 10:
        return result

    # Use the study's calendar origin, preserving both shelters in each date block.
    day = dates.map(pd.Timestamp.toordinal).to_numpy()
    blocks, inverse = np.unique((day + 1) // block_days, return_inverse=True)
    n = len(blocks)
    rng = np.random.default_rng(20261108 + block_days)
    multiplicity = rng.multinomial(n, np.full(n, 1 / n), size=2000)

    def resampled_f1(prediction):
        counts = np.zeros((n, 9, 10))
        pred = np.asarray(prediction, dtype=int)
        # The last column retains abstentions in each true stage's support.
        np.add.at(counts, (inverse, y.astype(int), np.where(pred < 0, 9, pred)), w)
        cm = np.einsum("rb,bkl->rkl", multiplicity, counts)
        tp = np.diagonal(cm[:, :, :9], axis1=1, axis2=2)
        denom = cm.sum(2) + cm[:, :, :9].sum(1)
        return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0).mean(1)

    gain = resampled_f1(candidate) - resampled_f1(reference)
    result.update(block_days=block_days, blocks=n, replicates=len(gain),
                  interval=np.quantile(gain, [.025, .975]).tolist())
    return result
