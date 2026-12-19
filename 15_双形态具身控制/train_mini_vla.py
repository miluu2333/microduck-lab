"""Rebuild the small demonstration policy on CPU using synthetic RGB lessons."""
import json
import math
import time
import mini_vla as model
import cv2
import numpy as np


def lessons(n, seed):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    while len(rows) < n:
        w, h = 160, 120
        channel = int(rng.integers(0, 3))
        approach, roll = rng.random(2) > .5
        frame = np.full((h, w, 3), rng.integers(20, 85), dtype=np.uint8)
        colour = rng.integers(20, 80, size=3)
        colour[channel] = rng.integers(160, 255)
        # Other objects remain visible; only the language-selected slot matters.
        distract = [38, 42, 54]
        distract[(channel+1)%3] = 200
        cv2.circle(frame, (int(rng.integers(8,152)), 25), int(rng.integers(5,20)), distract, -1)
        r = int(rng.integers(3, 33))
        cx = int(rng.integers(r, w-r))
        cy = int(rng.integers(42, 84))
        cv2.circle(frame, (cx, cy), r, colour.tolist(), -1)
        target = model.observe(frame, channel)
        if target is None:
            continue
        err = (cx + .5) / 80 - 1
        size = (2*r+1) / w
        speed = (1 if not roll else .82) * float(approach)
        speed *= np.clip((.265 - size) * 9, 0., 1.)
        speed *= np.clip((.34 - abs(err)) * 5., 0., 1.)
        labels.append([speed, np.clip(-2.2 * err, -1, 1)])
        rows.append(model.encode(target, approach, roll))
    return np.stack(rows), np.array(labels, dtype="float32")


def fit():
    start = time.perf_counter()
    X, Y = lessons(6000, 301)
    Xeval, Yeval = lessons(1500, 402)
    rng = np.random.default_rng(671)
    params = [rng.normal(0., .42, (5, 36)).astype("float32"), np.zeros(36, "float32"),
              rng.normal(0., .15, (36, 2)).astype("float32"), np.zeros(2, "float32")]
    ms = [np.zeros_like(a) for a in params]
    vs = [np.zeros_like(a) for a in params]
    w1, b1, w2, b2 = params
    for step in range(1, 4601):
        idx = rng.integers(0, len(X), 128)
        xx, yy = X[idx], Y[idx]
        hidden = np.tanh(xx @ w1 + b1)
        err = (hidden @ w2 + b2 - yy) / len(xx)
        dh = (err @ w2.T) * (1 - hidden * hidden)
        grads = [xx.T @ dh, dh.sum(0), hidden.T @ err, err.sum(0)]
        for a, m, v, g in zip(params, ms, vs, grads):
            m *= .9
            v *= .999
            m += .1 * g
            v += .001 * g * g
            a -= (.009 if step <= 3500 else .002) * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1.e-7)
    diff = model.network(Xeval, params) - Yeval
    metrics = dict(train=len(X), test=len(Xeval), steps=step, parameters=sum(a.size for a in params),
                   speed_mae_m_s=float(np.mean(np.abs(diff[:, 0])) * .20),
                   yaw_mae_rad_s=float(np.mean(np.abs(diff[:, 1])) * .55),
                   seconds=round(time.perf_counter() - start, 2),
                   scope="Synthetic circles with known label grammar; no real-world samples")
    model.MODEL.parent.mkdir(exist_ok=True)
    np.savez(model.MODEL, W1=w1, b1=b1, W2=w2, b2=b2)
    model.MODEL.with_name("mini_vla_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print(metrics)


if __name__ == "__main__":
    fit()

