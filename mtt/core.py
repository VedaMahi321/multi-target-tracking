"""Multi-target tracking from first principles.

State per target: [x, vx, y, vy] (nearly constant velocity), measurement: [x, y].
Everything here is written from the textbook definitions (Bar-Shalom, Li and
Kirubarajan, "Estimation with Applications to Tracking and Navigation", 2001;
Bar-Shalom, Willett and Tian, "Tracking and Data Fusion", 2011; Rahmathullah,
Garcia-Fernandez and Svensson, "Generalized optimal sub-pattern assignment
metric", FUSION 2017). NumPy only.
"""
from itertools import permutations
import numpy as np

# ---------------------------------------------------------------- models

def cv_model(T, q):
    """Constant-velocity model with piecewise-constant white acceleration of
    variance q (Bar-Shalom eq. 6.3.2-4), for the 4-state [x, vx, y, vy]."""
    F1 = np.array([[1.0, T], [0.0, 1.0]])
    G1 = np.array([[T * T / 2.0], [T]])
    Q1 = q * (G1 @ G1.T)
    Z = np.zeros((2, 2))
    F = np.block([[F1, Z], [Z, F1]])
    Q = np.block([[Q1, Z], [Z, Q1]])
    H = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])
    return F, Q, H


def kf_predict(x, P, F, Q):
    return F @ x, F @ P @ F.T + Q


def kf_update(x, P, z, H, R):
    nu = z - H @ x
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    I = np.eye(len(x))
    Pn = (I - K @ H) @ P @ (I - K @ H).T + K @ R @ K.T   # Joseph form
    return x + K @ nu, Pn, nu, S


def steady_gain(T, q, r, iters=2000):
    """Steady-state Kalman gain of one axis [pos, vel] by iterating the
    Riccati recursion."""
    F = np.array([[1.0, T], [0.0, 1.0]])
    G = np.array([[T * T / 2.0], [T]])
    Q = q * (G @ G.T)
    H = np.array([[1.0, 0.0]])
    P = np.eye(2) * 1e3
    for _ in range(iters):
        Pp = F @ P @ F.T + Q
        S = (H @ Pp @ H.T)[0, 0] + r
        K = Pp @ H.T / S
        P = (np.eye(2) - K @ H) @ Pp
    return K[:, 0]


def alpha_beta(T, q, r):
    """Closed-form steady-state alpha-beta gains (Kalata 1984) for the
    piecewise-constant white acceleration model. Tracking index
    lam = sigma_a T^2 / sigma_w."""
    lam = np.sqrt(q) * T * T / np.sqrt(r)
    s = np.sqrt(lam * lam + 8 * lam)
    alpha = -(lam * lam + 8 * lam - (lam + 4) * s) / 8.0
    beta = (lam * lam + 4 * lam - lam * s) / 4.0
    return alpha, beta


# ---------------------------------------------------------------- assignment

def hungarian(C):
    """Minimum-cost assignment for a rectangular cost matrix (n rows <= m
    columns after transposing if needed). Returns list of (row, col).
    Shortest augmenting path version with potentials, O(n^2 m)."""
    C = np.asarray(C, dtype=float)
    transposed = C.shape[0] > C.shape[1]
    if transposed:
        C = C.T
    n, m = C.shape
    INF = np.inf
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)      # p[j] = row matched to column j (1-based)
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j] != 0]
    if transposed:
        pairs = [(c, r) for r, c in pairs]
    return sorted(pairs)


def brute_assignment(C):
    """Exhaustive minimum-cost assignment, for checking."""
    C = np.asarray(C, dtype=float)
    n, m = C.shape
    best, arg = np.inf, None
    if n <= m:
        for perm in permutations(range(m), n):
            c = sum(C[i, perm[i]] for i in range(n))
            if c < best:
                best, arg = c, [(i, perm[i]) for i in range(n)]
    else:
        for perm in permutations(range(n), m):
            c = sum(C[perm[j], j] for j in range(m))
            if c < best:
                best, arg = c, sorted((perm[j], j) for j in range(m))
    return best, sorted(arg)


# ---------------------------------------------------------------- GOSPA

def gospa(X, Y, c=10.0, p=2):
    """GOSPA with alpha = 2 (Rahmathullah et al. 2017).

    d^p = min over assignments [ sum_assigned min(d, c)^p
          + c^p / 2 * (#missed + #false) ].
    Returns (distance, localisation part, missed, false)."""
    X = np.atleast_2d(np.asarray(X, dtype=float)).reshape(-1, 2)
    Y = np.atleast_2d(np.asarray(Y, dtype=float)).reshape(-1, 2)
    nx, ny = len(X), len(Y)
    if nx == 0 and ny == 0:
        return 0.0, 0.0, 0, 0
    half = c ** p / 2.0
    N = nx + ny
    C = np.full((N, N), 0.0)
    # real-real block
    for i in range(nx):
        for j in range(ny):
            C[i, j] = min(np.linalg.norm(X[i] - Y[j]), c) ** p
    C[:nx, ny:] = half          # X unassigned (missed)
    C[nx:, :ny] = half          # Y unassigned (false)
    C[nx:, ny:] = 0.0           # dummy-dummy
    pairs = hungarian(C)
    loc, missed, false = 0.0, 0, 0
    total = 0.0
    for i, j in pairs:
        total += C[i, j]
        if i < nx and j < ny:
            d = np.linalg.norm(X[i] - Y[j])
            if d < c:
                loc += d ** p
            else:             # counts as one missed and one false
                missed += 1
                false += 1
        elif i < nx:
            missed += 1
        elif j < ny:
            false += 1
    return total ** (1.0 / p), loc, missed, false


def gospa_brute(X, Y, c=10.0, p=2):
    """Exhaustive GOSPA over all partial injective assignments, for checking."""
    X = np.asarray(X, dtype=float).reshape(-1, 2)
    Y = np.asarray(Y, dtype=float).reshape(-1, 2)
    nx, ny = len(X), len(Y)
    best = np.inf

    def rec(i, usedY, acc, nass):
        nonlocal best
        if i == nx:
            val = acc + c ** p / 2.0 * (nx + ny - 2 * nass)
            best = min(best, val)
            return
        rec(i + 1, usedY, acc, nass)             # X[i] unassigned
        for j in range(ny):
            if not usedY[j]:
                d = np.linalg.norm(X[i] - Y[j])
                if d < c:
                    usedY[j] = True
                    rec(i + 1, usedY, acc + d ** p, nass + 1)
                    usedY[j] = False

    rec(0, [False] * ny, 0.0, 0)
    return best ** (1.0 / p)


# ---------------------------------------------------------------- PDA / JPDA

def gauss(nu, S):
    d = len(nu)
    return np.exp(-0.5 * nu @ np.linalg.solve(S, nu)) / np.sqrt((2 * np.pi) ** d * np.linalg.det(S))


def pda_weights(nus, S, Pd, PG, lam):
    """Nonparametric PDA association probabilities (Bar-Shalom eq. 3.4.2-6):
    L_i = Pd N(nu_i; 0, S) / lam, beta_i = L_i / (1 - Pd PG + sum L),
    beta_0 = (1 - Pd PG) / (1 - Pd PG + sum L)."""
    L = np.array([Pd * gauss(nu, S) / lam for nu in nus]) if len(nus) else np.zeros(0)
    den = 1.0 - Pd * PG + L.sum()
    return (1.0 - Pd * PG) / den, L / den


def pda_combine(x, P, nus, S, H, beta0, betas):
    """Combined update for given association weights (Bar-Shalom 3.4.3)."""
    K = P @ H.T @ np.linalg.inv(S)
    if len(nus) == 0:
        return x.copy(), P.copy()
    nus = np.asarray(nus)
    nu = (betas[:, None] * nus).sum(axis=0)
    xn = x + K @ nu
    Pc = P - K @ S @ K.T
    spread = sum(b * np.outer(v, v) for b, v in zip(betas, nus)) - np.outer(nu, nu)
    Pn = beta0 * P + (1 - beta0) * Pc + K @ spread @ K.T
    return xn, Pn


def gate(nu, S, g2):
    return nu @ np.linalg.solve(S, nu) <= g2


def chi2_2_cdf(g2):
    """CDF of chi-square with 2 degrees of freedom."""
    return 1.0 - np.exp(-g2 / 2.0)


def pdaf_update(x, P, Z, H, R, Pd, lam, g2):
    """One PDAF update with elliptic gate g2 (chi-square, 2 dof)."""
    S = H @ P @ H.T + R
    zhat = H @ x
    nus = [z - zhat for z in Z if gate(z - zhat, S, g2)]
    PG = chi2_2_cdf(g2)
    b0, b = pda_weights(nus, S, Pd, PG, lam)
    return pda_combine(x, P, nus, S, H, b0, b) + (b0, b)


def jpda_events(gated):
    """All feasible joint events. gated[t] = list of measurement indices in the
    gate of target t. An event is a tuple a with a[t] = measurement index or -1,
    no measurement used twice."""
    T = len(gated)
    out = []

    def rec(t, used, cur):
        if t == T:
            out.append(tuple(cur))
            return
        rec(t + 1, used, cur + [-1])
        for j in gated[t]:
            if j not in used:
                rec(t + 1, used | {j}, cur + [j])

    rec(0, frozenset(), [])
    return out


def jpda_marginals(lik, gated, Pd, PG, lam):
    """Marginal association probabilities beta[t, j] (last column = missed).

    lik[t][j] = N(z_j; zhat_t, S_t). Event weight (nonparametric, Bar-Shalom
    eq. 6.2.4-4 with gating): prod over detected t of Pd lik[t][j] / lam,
    times prod over undetected t of (1 - Pd PG)."""
    T = len(gated)
    m = lik.shape[1]
    beta = np.zeros((T, m + 1))
    tot = 0.0
    for ev in jpda_events(gated):
        w = 1.0
        for t, j in enumerate(ev):
            w *= (Pd * lik[t, j] / lam) if j >= 0 else (1.0 - Pd * PG)
        tot += w
        for t, j in enumerate(ev):
            beta[t, j if j >= 0 else m] += w
    return beta / tot


def jpda_update(xs, Ps, Z, H, R, Pd, lam, g2):
    """One JPDA update for all targets (shared measurements)."""
    Z = np.asarray(Z).reshape(-1, 2)
    T, m = len(xs), len(Z)
    Ss = [H @ P @ H.T + R for P in Ps]
    lik = np.zeros((T, m))
    gated = []
    for t in range(T):
        g = []
        for j in range(m):
            nu = Z[j] - H @ xs[t]
            if gate(nu, Ss[t], g2):
                g.append(j)
                lik[t, j] = gauss(nu, Ss[t])
        gated.append(g)
    PG = chi2_2_cdf(g2)
    beta = jpda_marginals(lik, gated, Pd, PG, lam)
    out = []
    for t in range(T):
        idx = gated[t]
        nus = [Z[j] - H @ xs[t] for j in idx]
        out.append(pda_combine(xs[t], Ps[t], nus, Ss[t], H, beta[t, m], beta[t, idx]))
    return out, beta


# ---------------------------------------------------------------- track management

def m_of_n(detections, M, N):
    """Confirm when at least M of the first N scans have a detection.
    Returns the scan index (0-based) at which it is confirmed, or -1."""
    hits = 0
    for k, d in enumerate(detections[:N]):
        hits += int(d)
        if hits >= M:
            return k
    return -1


def binom_tail(N, M, p):
    """P(Bin(N, p) >= M)."""
    from math import comb
    return sum(comb(N, k) * p ** k * (1 - p) ** (N - k) for k in range(M, N + 1))


# ---------------------------------------------------------------- scenario

def crossing_scenario(steps=40, T=1.0, q=0.05, seed=0):
    """Two targets that cross at the middle of the run. Returns truth list of
    (2, 4) state arrays."""
    rng = np.random.default_rng(seed)
    F, Q, _ = cv_model(T, q)
    x = [np.array([-40.0, 2.0, -10.0, 0.5]), np.array([-40.0, 2.0, 10.0, -0.5])]
    truth = []
    for _ in range(steps):
        truth.append(np.array(x))
        x = [F @ xi + rng.multivariate_normal(np.zeros(4), Q) for xi in x]
    return truth


def measure(states, H, R, Pd, lam, area, rng):
    """Detections of each target with probability Pd plus Poisson clutter of
    density lam (per unit area) uniform over area = (xmin, xmax, ymin, ymax)."""
    Z = []
    for s in states:
        if rng.random() < Pd:
            Z.append(H @ s + rng.multivariate_normal(np.zeros(2), R))
    x0, x1, y0, y1 = area
    nc = rng.poisson(lam * (x1 - x0) * (y1 - y0))
    for _ in range(nc):
        Z.append(np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)]))
    return np.array(Z).reshape(-1, 2)


def run_known_targets(truth, method, T=1.0, q=0.05, r=1.0, Pd=0.9, lam=1e-3,
                      g2=9.21, area=(-60, 60, -30, 30), seed=1, c=10.0):
    """Track a known number of targets (initialised at truth) with 'gnn' or
    'jpda'. Returns per-scan GOSPA list and count of identity swaps."""
    rng = np.random.default_rng(seed)
    F, Q, H = cv_model(T, q)
    R = r * np.eye(2)
    xs = [s.copy() for s in truth[0]]
    Ps = [np.diag([r, 1.0, r, 1.0]) for _ in xs]
    g = []
    swaps = 0
    prev = None
    for k, st in enumerate(truth):
        if k > 0:
            for t in range(len(xs)):
                xs[t], Ps[t] = kf_predict(xs[t], Ps[t], F, Q)
        Z = measure(st, H, R, Pd, lam, area, rng)
        if method == "jpda":
            res, _ = jpda_update(xs, Ps, Z, H, R, Pd, lam, g2)
            xs = [a[0] for a in res]
            Ps = [a[1] for a in res]
        elif method == "gnn":
            BIG = 1e6
            Cm = np.full((len(xs), max(len(Z), 1)), BIG)
            for t in range(len(xs)):
                S = H @ Ps[t] @ H.T + R
                for j in range(len(Z)):
                    nu = Z[j] - H @ xs[t]
                    d2 = nu @ np.linalg.solve(S, nu)
                    if d2 <= g2:
                        Cm[t, j] = d2
            if len(Z):
                for t, j in hungarian(Cm):
                    if Cm[t, j] < BIG:
                        xs[t], Ps[t], _, _ = kf_update(xs[t], Ps[t], Z[j], H, R)
        else:
            raise ValueError(method)
        est = np.array([[x[0], x[2]] for x in xs])
        tru = np.array([[s[0], s[2]] for s in st])
        g.append(gospa(tru, est, c=c)[0])
        # identity: which truth is each track closest to
        lab = tuple(int(np.argmin([np.linalg.norm(e - tt) for tt in tru])) for e in est)
        if prev is not None and lab != prev and len(set(lab)) == len(lab):
            swaps += 1
        if len(set(lab)) == len(lab):
            prev = lab
    return np.array(g), swaps
