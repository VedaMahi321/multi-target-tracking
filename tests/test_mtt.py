import numpy as np
import pytest
from mtt import (cv_model, kf_predict, kf_update, steady_gain, alpha_beta,
                 hungarian, brute_assignment, gospa, gospa_brute, gauss,
                 pda_weights, pda_combine, pdaf_update, chi2_2_cdf,
                 jpda_marginals, jpda_update, m_of_n, binom_tail,
                 crossing_scenario, run_known_targets)
from mtt.core import measure


@pytest.mark.parametrize("T,q,r", [(1.0, 0.1, 1.0), (0.5, 2.0, 0.3), (2.0, 0.01, 4.0)])
def test_riccati_matches_alpha_beta(T, q, r):
    K = steady_gain(T, q, r)
    a, b = alpha_beta(T, q, r)
    assert abs(K[0] - a) < 1e-9
    assert abs(K[1] - b / T) < 1e-9


def test_kalman_consistency_nees_nis():
    rng = np.random.default_rng(0)
    F, Q, H = cv_model(1.0, 0.1)
    R = np.eye(2)
    nees, nis = [], []
    for _ in range(300):
        x = np.array([0, 1, 0, 1.0])
        xh = x + rng.multivariate_normal(np.zeros(4), np.eye(4))
        P = np.eye(4)
        for _ in range(30):
            x = F @ x + rng.multivariate_normal(np.zeros(4), Q)
            xh, P = kf_predict(xh, P, F, Q)
            z = H @ x + rng.multivariate_normal(np.zeros(2), R)
            xh, P, nu, S = kf_update(xh, P, z, H, R)
            e = x - xh
            nees.append(e @ np.linalg.solve(P, e))
            nis.append(nu @ np.linalg.solve(S, nu))
    # 9000 samples: chi-square(4) mean 4, chi-square(2) mean 2, std of mean ~0.03 and ~0.02
    assert abs(np.mean(nees) - 4) < 0.15
    assert abs(np.mean(nis) - 2) < 0.1


def test_hungarian_equals_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n, m = rng.integers(1, 7, 2)
        C = rng.random((n, m)) * 10
        pairs = hungarian(C)
        best, _ = brute_assignment(C)
        assert len(pairs) == min(n, m)
        assert len({i for i, _ in pairs}) == len(pairs) == len({j for _, j in pairs})
        assert abs(sum(C[i, j] for i, j in pairs) - best) < 1e-9


def test_gospa_equals_brute_force_and_limits():
    rng = np.random.default_rng(2)
    for _ in range(300):
        X = rng.uniform(0, 25, (rng.integers(0, 5), 2))
        Y = rng.uniform(0, 25, (rng.integers(0, 5), 2))
        if len(X) + len(Y) == 0:
            continue
        assert abs(gospa(X, Y)[0] - gospa_brute(X, Y)) < 1e-9
    c = 10.0
    assert gospa([[0, 0], [5, 5]], [[5, 5], [0, 0]], c=c)[0] == 0
    # one missed target costs c / 2^(1/p)
    assert abs(gospa([[0, 0]], np.zeros((0, 2)), c=c)[0] - c / np.sqrt(2)) < 1e-12
    # a far estimate counts as one missed plus one false: c
    d, loc, mi, fa = gospa([[0, 0]], [[50, 0]], c=c)
    assert abs(d - c) < 1e-12 and (mi, fa) == (1, 1)
    # triangle inequality on random sets
    for _ in range(200):
        A, B, C3 = (rng.uniform(0, 25, (rng.integers(0, 4), 2)) for _ in range(3))
        if min(len(A) + len(B), len(B) + len(C3), len(A) + len(C3)) == 0:
            continue
        assert gospa(A, C3)[0] <= gospa(A, B)[0] + gospa(B, C3)[0] + 1e-9


def test_pdaf_reduces_to_kalman_without_clutter():
    F, Q, H = cv_model(1.0, 0.1)
    R = np.eye(2)
    x = np.array([1.0, 0.5, -2.0, 0.3])
    P = np.diag([2.0, 1.0, 2.0, 1.0])
    z = np.array([1.7, -1.2])
    xk, Pk, _, _ = kf_update(x, P, z, H, R)
    # Pd = 1 and gate covering everything: beta_0 -> 0 as clutter density -> 0
    xp, Pp, b0, b = pdaf_update(x, P, [z], H, R, Pd=1.0, lam=1e-12, g2=1e6)
    assert b0 < 1e-9 and abs(b[0] - 1) < 1e-9
    assert np.allclose(xp, xk, atol=1e-8) and np.allclose(Pp, Pk, atol=1e-8)


def test_pdaf_covariance_bounds():
    rng = np.random.default_rng(3)
    F, Q, H = cv_model(1.0, 0.1)
    R = np.eye(2)
    x = np.zeros(4)
    P = np.eye(4) * 3
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    Pc = P - K @ S @ K.T
    for _ in range(100):
        nus = list(rng.normal(0, 2, (rng.integers(1, 5), 2)))
        b0, b = pda_weights(nus, S, 0.9, 0.99, 0.01)
        assert abs(b0 + b.sum() - 1) < 1e-12
        _, Pn = pda_combine(x, P, nus, S, H, b0, b)
        # Pn - Pc is the spread term plus beta0 (P - Pc): positive semidefinite
        assert np.linalg.eigvalsh(Pn - Pc).min() > -1e-9


def test_pdaf_beats_nearest_neighbour_in_clutter():
    F, Q, H = cv_model(1.0, 0.05)
    R = np.eye(2)
    lost = {"nn": 0, "pdaf": 0}
    runs = 150
    for meth in lost:
        for s in range(runs):
            rng = np.random.default_rng(s)
            x = np.array([0, 1.0, 0, 0.5])
            xh, P = x.copy(), np.eye(4)
            for k in range(50):
                x = F @ x + rng.multivariate_normal(np.zeros(4), Q)
                if k:
                    xh, P = kf_predict(xh, P, F, Q)
                Z = measure([x], H, R, 0.9, 0.01, (x[0] - 15, x[0] + 15, x[2] - 15, x[2] + 15), rng)
                if meth == "pdaf":
                    xh, P, _, _ = pdaf_update(xh, P, Z, H, R, 0.9, 0.01, 9.21)
                else:
                    S = H @ P @ H.T + R
                    d = [(z - H @ xh) @ np.linalg.solve(S, z - H @ xh) for z in Z]
                    if d and min(d) <= 9.21:
                        xh, P, _, _ = kf_update(xh, P, Z[int(np.argmin(d))], H, R)
            lost[meth] += np.hypot(x[0] - xh[0], x[2] - xh[2]) > 5
    assert lost["pdaf"] < lost["nn"] / 2


def test_jpda_single_target_equals_pda():
    rng = np.random.default_rng(4)
    for _ in range(50):
        S = np.array([[2.0, 0.3], [0.3, 1.5]])
        nus = rng.normal(0, 1.5, (rng.integers(1, 5), 2))
        lik = np.array([[gauss(n, S) for n in nus]])
        beta = jpda_marginals(lik, [list(range(len(nus)))], 0.9, 0.97, 0.02)
        b0, b = pda_weights(list(nus), S, 0.9, 0.97, 0.02)
        assert np.allclose(beta[0, :-1], b) and abs(beta[0, -1] - b0) < 1e-12


def test_jpda_two_by_two_by_hand():
    lik = np.array([[0.05, 0.02], [0.01, 0.04]])
    Pd, PG, lam = 0.9, 0.99, 0.01
    a, m = Pd / lam, 1 - Pd * PG
    ev = {(-1, -1): m * m,
          (0, -1): a * lik[0, 0] * m, (1, -1): a * lik[0, 1] * m,
          (-1, 0): m * a * lik[1, 0], (-1, 1): m * a * lik[1, 1],
          (0, 1): a * lik[0, 0] * a * lik[1, 1], (1, 0): a * lik[0, 1] * a * lik[1, 0]}
    tot = sum(ev.values())
    want = np.zeros((2, 3))
    for (j1, j2), w in ev.items():
        want[0, j1 if j1 >= 0 else 2] += w / tot
        want[1, j2 if j2 >= 0 else 2] += w / tot
    got = jpda_marginals(lik, [[0, 1], [0, 1]], Pd, PG, lam)
    assert np.allclose(got, want, atol=1e-14)
    assert np.allclose(got.sum(axis=1), 1)


def test_jpda_separated_targets_equal_independent_pdaf():
    F, Q, H = cv_model(1.0, 0.1)
    R = np.eye(2)
    xs = [np.array([0, 1.0, 0, 0]), np.array([100, -1.0, 0, 0])]
    Ps = [np.eye(4), np.eye(4)]
    Z = np.array([[0.5, 0.3], [-0.8, 1.1], [100.4, -0.2], [99.1, 0.9], [50, 50]])
    res, _ = jpda_update(xs, Ps, Z, H, R, 0.9, 1e-3, 9.21)
    for t in range(2):
        xp, Pp, _, _ = pdaf_update(xs[t], Ps[t], Z, H, R, 0.9, 1e-3, 9.21)
        assert np.allclose(res[t][0], xp) and np.allclose(res[t][1], Pp)


@pytest.mark.parametrize("M,N,p", [(2, 3, 0.9), (3, 5, 0.7), (2, 4, 0.05)])
def test_m_of_n_confirmation_probability(M, N, p):
    rng = np.random.default_rng(5)
    n = 60000
    conf = np.mean([m_of_n(rng.random(N) < p, M, N) >= 0 for _ in range(n)])
    want = binom_tail(N, M, p)
    assert abs(conf - want) < 4 * np.sqrt(want * (1 - want) / n) + 1e-4


def test_gate_probability_chi2():
    rng = np.random.default_rng(6)
    S = np.array([[3.0, 1.0], [1.0, 2.0]])
    L = np.linalg.cholesky(S)
    v = (L @ rng.standard_normal((2, 200000))).T
    d2 = np.einsum("ij,jk,ik->i", v, np.linalg.inv(S), v)
    for g2 in (1.0, 5.99, 9.21):
        assert abs(np.mean(d2 <= g2) - chi2_2_cdf(g2)) < 0.004


def test_known_target_trackers_separated_targets_no_clutter():
    truth = crossing_scenario(steps=25, seed=3)
    truth = [np.array([s[0], s[1] + np.array([0, 0, 40, 0])]) for s in truth]
    for meth in ("gnn", "jpda"):
        g, _ = run_known_targets(truth, meth, Pd=1.0, lam=1e-9, seed=7)
        assert g.max() < 4.0
