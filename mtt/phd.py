"""Gaussian-mixture PHD filter (Vo and Ma, "The Gaussian mixture probability
hypothesis density filter", IEEE Trans. Signal Processing 54(11), 2006).

The PHD D(x) is the first moment of the multi-target state: its integral over a
region is the expected number of targets there. For linear-Gaussian motion and
measurements, Gaussian birth, constant survival ps and detection Pd, the PHD
stays a Gaussian mixture, so it is carried as a list of (weight, mean, cov).

Unlike the JPDA in core.py, the number of targets is not known: targets are
born, die and are counted from the total weight.
"""
import numpy as np

from .core import kf_predict


def gm_predict(comps, F, Q, ps, birth):
    """Survivors (weight * ps, Kalman prediction) plus birth components."""
    out = []
    for w, m, P in comps:
        mp, Pp = kf_predict(m, P, F, Q)
        out.append((ps * w, mp, Pp))
    out.extend((w, m.copy(), P.copy()) for w, m, P in birth)
    return out


def gm_update(comps, Z, H, R, Pd, kappa):
    """PHD update. kappa is the clutter intensity at each measurement (a
    scalar for uniform clutter). Missed-detection terms keep weight (1 - Pd) w;
    each measurement z adds terms with weight
        Pd w q(z) / (kappa + sum_j Pd w_j q_j(z)),
    where q is the predicted measurement likelihood."""
    out = [((1.0 - Pd) * w, m, P) for w, m, P in comps]
    pre = []
    for w, m, P in comps:
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        Pn = (np.eye(len(m)) - K @ H) @ P
        pre.append((w, H @ m, S, np.linalg.inv(S), np.linalg.det(S), m, K, Pn))
    for z in np.atleast_2d(Z).reshape(-1, H.shape[0]):
        terms = []
        for w, zp, S, Si, dS, m, K, Pn in pre:
            nu = z - zp
            q = np.exp(-0.5 * nu @ Si @ nu) / np.sqrt((2 * np.pi) ** len(z) * dS)
            terms.append((Pd * w * q, m + K @ nu, Pn))
        den = kappa + sum(t[0] for t in terms)
        out.extend((a / den, mm, PP) for a, mm, PP in terms)
    return out


def gm_prune_merge(comps, T=1e-5, U=4.0, Jmax=100):
    """Drop weights below T; merge components within Mahalanobis distance^2 U
    of the heaviest one, keeping weight, mean and second moment; keep Jmax."""
    comps = [c for c in comps if c[0] > T]
    out = []
    while comps:
        j = int(np.argmax([c[0] for c in comps]))
        wj, mj, Pj = comps[j]
        Pji = np.linalg.inv(Pj)
        near = [c for c in comps if (c[1] - mj) @ Pji @ (c[1] - mj) <= U]
        far = [c for c in comps if (c[1] - mj) @ Pji @ (c[1] - mj) > U]
        out.append(merge(near))
        comps = far
    out.sort(key=lambda c: -c[0])
    return out[:Jmax]


def merge(comps):
    """Moment-matched merge: same total weight, mean and covariance."""
    w = sum(c[0] for c in comps)
    m = sum(c[0] * c[1] for c in comps) / w
    P = sum(c[0] * (c[2] + np.outer(c[1] - m, c[1] - m)) for c in comps) / w
    return (w, m, P)


def gm_estimate(comps, thresh=0.5):
    """State estimates: each component with weight > thresh, repeated
    round(weight) times (Vo and Ma, Table III)."""
    X = []
    for w, m, _ in comps:
        if w > thresh:
            X.extend([m] * max(1, int(round(w))))
    return np.array(X).reshape(-1, len(comps[0][1]) if comps else 4)


def expected_number(comps):
    return float(sum(c[0] for c in comps))


# ---------------------------------------------------------------- scenario

def birth_death_scenario(steps=60, T=1.0, q=0.05, seed=0):
    """Targets that appear and disappear at known times.
    Returns truth: list of (n_k, 4) arrays."""
    from .core import cv_model
    rng = np.random.default_rng(seed)
    F, Q, _ = cv_model(T, q)
    # (birth step, death step, initial state)
    plan = [(0, 45, [-30.0, 1.0, -30.0, 1.0]),
            (10, 60, [30.0, -1.0, -30.0, 1.0]),
            (20, 50, [0.0, 0.0, 30.0, -1.0]),
            (35, 60, [-30.0, 1.0, 30.0, -1.0])]
    live = {}
    truth = []
    for k in range(steps):
        for i, (b, d, x0) in enumerate(plan):
            if k == b:
                live[i] = np.array(x0)
            if k == d and i in live:
                del live[i]
        truth.append(np.array([live[i] for i in sorted(live)]).reshape(-1, 4))
        for i in live:
            live[i] = F @ live[i] + rng.multivariate_normal(np.zeros(4), Q)
    return truth, [np.array(p[2]) for p in plan]


def run_phd(truth, birth_means, T=1.0, q=0.05, r=1.0, Pd=0.9, lam=1e-3,
            area=(-60, 60, -60, 60), ps=0.99, wb=0.03, seed=1):
    """GM-PHD on a scenario; birth components at the known entry points.
    Returns per-step (estimate count, true count, GOSPA)."""
    from .core import cv_model, measure, gospa
    rng = np.random.default_rng(seed)
    F, Q, H = cv_model(T, q)
    R = r * np.eye(2)
    Pb = np.diag([4.0, 1.0, 4.0, 1.0])
    birth = [(wb, m, Pb) for m in birth_means]
    kappa = lam
    comps = []
    out = []
    for X in truth:
        comps = gm_predict(comps, F, Q, ps, birth)
        Z = measure(X, H, R, Pd, lam, area, rng)
        comps = gm_prune_merge(gm_update(comps, Z, H, R, Pd, kappa))
        Xh = gm_estimate(comps)
        d = gospa(X[:, [0, 2]] if len(X) else np.zeros((0, 2)),
                  Xh[:, [0, 2]] if len(Xh) else np.zeros((0, 2)))[0]
        out.append((len(Xh), len(X), d, expected_number(comps)))
    return out
