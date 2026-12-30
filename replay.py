"""Fit a layer-20 ridge classifier and replay an independent third-view gate."""

import os

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

from pathlib import Path
import json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def require(test, message):
    if not test:
        raise ValueError(message)


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def auc(errors, risk):
    """Empirical P(error outranks correct), with ties worth half."""
    gap = risk[errors, None] - risk[~errors]
    require(gap.size > 0, "AUROC requires both classes")
    return float(((gap > 0) + 0.5 * (gap == 0)).mean())


def distill(h0, h1, z0, z1, group, log_probs=False):
    """The fit sees no gold labels. Each held-out group has three distinct intents."""
    require(
        np.array_equal(np.unique(group, return_counts=True)[1], [120] * 5),
        "unexpected folds",
    )
    # Layout 1 prints B,C,A in the slots originally occupied by A,B,C.
    aligned = z1[:, [2, 0, 1]]
    teacher = (z0 + aligned) / 2
    if log_probs:
        teacher = np.log(np.clip((softmax(z0) + softmax(aligned)) / 2, 1e-6, 1))
    teacher -= teacher.mean(1, keepdims=True)
    out = np.zeros((2, len(group), 3))
    for g in np.unique(group):
        test = group == g
        train = ~test
        x = np.vstack((h0[train], h1[train]))
        y = np.vstack((teacher[train], teacher[train][:, [1, 2, 0]]))
        mean = x.mean(0)
        scale = np.maximum(x.std(0), 1e-6) * np.sqrt(x.shape[1])
        x = (x - mean) / scale
        bias = y.mean(0)
        # Dual ridge with lambda=1, intercept unpenalized.
        weights = np.linalg.solve(x @ x.T + np.eye(len(x)), y - bias)
        for i, h in enumerate((h0, h1)):
            out[i, test] = ((h[test] - mean) / scale @ x.T) @ weights + bias
    return out[0], out[1][:, [2, 0, 1]]


def classify(data, log_probs=False):
    h0, h1, z0, z1 = [
        data[k].astype(np.float64) for k in ("p0_h20", "p1_h20", "p0_z", "p1_z")
    ]
    group = data["group"]
    first, second = distill(h0, h1, z0, z1, group, log_probs)
    raw = z0.argmax(1)
    p = softmax(first)
    # Offline, batch-level budget. Choose rows without consulting the gold labels.
    check = np.argsort(p.max(1), kind="stable")[:150]
    final = first.argmax(1)
    final[check] = (first[check] + second[check]).argmax(1)
    gold = data["label"]
    errors = raw != gold
    return dict(
        raw=int((~errors).sum()),
        single=int((first.argmax(1) == gold).sum()),
        rechecked=len(check),
        cascade=int((final == gold).sum()),
        raw_auc=round(auc(errors, 1 - softmax(z0).max(1)), 6),
        probe_auc=round(auc(errors, 1 - p[np.arange(len(p)), raw]), 6),
        by_fold=[
            [
                int((raw[group == i] == gold[group == i]).sum()),
                int((final[group == i] == gold[group == i]).sum()),
            ]
            for i in range(5)
        ],
    )


def decisions(total, active):
    risk = np.sort(total, axis=1)[:, :2].sum(1) / 3
    risk[~active] = -np.inf
    top = np.argsort(-risk.reshape(5, 120), kind="stable")[:, :24]
    return total.argmax(1), np.sort(top + 120 * np.arange(5)[:, None], axis=1)


def review(d, rep):
    """Reconstruct requests before consulting the dense run. Refuse missing trace rows."""
    prior = softmax(d["first_two"][0]) + np.roll(softmax(d["first_two"][1]), -1, axis=1)
    s = np.sort(prior, axis=1)
    eps = 1e-12
    fixed = s[:, 2] - s[:, 1] > 1 + eps
    upper = (s[:, 0] + s[:, 1] + 1) / 3
    observed = d["ids" + rep]
    lookup = dict(zip(observed, d["compact" + rep], strict=True))
    totals = prior.copy()

    def query(ids):
        for i in ids:
            require(i in lookup, "query missing from compact trace")
            totals[i] += np.roll(softmax(lookup[i]), -2)

    query(np.flatnonzero(~fixed))
    risk = np.sort(totals, axis=1)[:, :2].sum(1) / 3
    risk[fixed] = -np.inf
    threshold = np.sort(risk.reshape(5, 120), axis=1)[:, -24].repeat(120)
    extra = fixed & (upper + eps >= threshold)
    query(np.flatnonzero(extra))
    active = ~fixed | extra
    require(np.array_equal(np.flatnonzero(active), observed), "different request set")
    preds, queue = decisions(totals, active)
    require(
        np.array_equal(queue, np.sort(d["queue" + rep], axis=1)),
        "recorded queue differs",
    )
    dense = prior + np.roll(softmax(d["dense" + rep]), -2, axis=1)
    full, ref = decisions(dense, np.ones(len(dense), dtype=bool))
    return dict(
        first_batch=int((~fixed).sum()),
        extra=int(extra.sum()),
        skipped=int((~active).sum()),
        flips=int((preds != full).sum()),
        queue_replacements=int(np.setdiff1d(ref, queue).size),
    )


def main():
    manifest = json.loads((DATA / "checksums.json").read_text())
    for name in ("classifier.npz", "review.npz"):
        require(
            hashlib.sha256((DATA / name).read_bytes()).hexdigest() == manifest[name],
            f"checksum failed: {name}",
        )
    with np.load(DATA / "classifier.npz", allow_pickle=False) as data:
        result = classify(data)
    with np.load(DATA / "review.npz", allow_pickle=False) as data:
        runs = [review(data, r) for r in ("1", "2")]
    print("Banking77 | 600 messages | 5 held-out groups | 3 choices")
    for k in ("raw", "single", "cascade"):
        print(f"{k:8} {result[k]:3}/600  {result[k] / 6:.2f}%")
    print(
        f"Error detection AUROC  {result['raw_auc']:.3f} -> {result['probe_auc']:.3f}"
    )
    print("Correct by fold [raw, cascade]", result["by_fold"])
    for i, run in enumerate(runs, 1):
        print(f"Review run {i}:", run)
    require(
        dict(classifier=result, review=runs)
        == json.loads((DATA / "expected.json").read_text()),
        "metrics differ from reference",
    )
    print("PASS: metrics match the reference")


if __name__ == "__main__":
    main()
