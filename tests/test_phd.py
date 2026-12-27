import numpy as np
from mtt import cv_model, kf_predict, kf_update
from mtt.phd import (gm_predict, gm_update, gm_prune_merge, merge, gm_estimate,
                     expected_number, birth_death_scenario, run_phd)

F, Q, H = cv_model(1.0, 0.1)
R = np.eye(2)


def comp(w, m, P):
    return (w, np.array(m, float), np.array(P, float))


def test_single_target_reduces_to_kalman():
    # Pd = 1, no clutter, one component of weight 1: the PHD update is the Kalman filter
    m0, P0 = np.array([0.0, 1, 0, 1]), np.diag([4.0, 1, 4, 1])
    c = gm_predict([(1.0, m0, P0)], F, Q, 1.0, [])
    z = np.array([[1.3, 0.7]])
    out = gm_update(c, z, H, R, 1.0, 0.0)
    w = [o[0] for o in out]
    mk, Pk = kf_predict(m0, P0, F, Q)
    xk, Pkn, _, _ = kf_update(mk, Pk, z[0], H, R)
    assert abs(w[0]) < 1e-15 and abs(w[1] - 1) < 1e-12
    assert np.allclose(out[1][1], xk, atol=1e-12) and np.allclose(out[1][2], Pkn, atol=1e-12)


def test_missed_detection_and_prediction_weights():
    c = [comp(0.7, [0, 0, 0, 0], np.eye(4)), comp(0.2, [10, 0, 10, 0], np.eye(4))]
    birth = [comp(0.05, [0, 0, 0, 0], np.eye(4))]
    p = gm_predict(c, F, Q, 0.95, birth)
    assert abs(expected_number(p) - (0.95 * 0.9 + 0.05)) < 1e-12
    u = gm_update(p, np.zeros((0, 2)), H, R, 0.8, 1e-3)
    assert abs(expected_number(u) - 0.2 * expected_number(p)) < 1e-12


def test_each_isolated_measurement_adds_at_most_one_target():
    # an isolated measurement adds weight sum_j Pd w_j q_j / (kappa + sum ...) <= 1,
    # equal to 1 when there is no clutter
    c = [comp(1.0, [0, 0, 0, 0], np.eye(4)), comp(1.0, [40, 0, 40, 0], np.eye(4))]
    Z = np.array([[0.2, -0.1], [40.3, 39.8]])
    for kappa, expect in [(0.0, 2.0), (1e-3, None)]:
        u = gm_update(c, Z, H, R, 0.9, kappa)
        det = expected_number(u) - 0.1 * 2
        if expect is not None:
            assert abs(det - expect) < 1e-12
        else:
            assert 0 < det < 2
    # far-away measurement under clutter contributes almost nothing
    u = gm_update(c, np.array([[-500.0, 500.0]]), H, R, 0.9, 1e-3)
    assert expected_number(u) - 0.2 < 1e-10


def test_merge_keeps_weight_mean_and_second_moment():
    rng = np.random.default_rng(0)
    cs = []
    for _ in range(5):
        A = rng.normal(size=(4, 4))
        cs.append((rng.uniform(0.1, 1), rng.normal(size=4), A @ A.T + np.eye(4)))
    w, m, P = merge(cs)
    W = sum(c[0] for c in cs)
    assert abs(w - W) < 1e-12
    assert np.allclose(m, sum(c[0] * c[1] for c in cs) / W)
    second = sum(c[0] * (c[2] + np.outer(c[1], c[1])) for c in cs) / W
    assert np.allclose(P + np.outer(m, m), second)
    # prune/merge with no pruning keeps the total weight
    pm = gm_prune_merge(cs, T=0.0, U=1e9)
    assert len(pm) == 1 and abs(pm[0][0] - W) < 1e-12


def test_estimate_extraction():
    c = [comp(1.6, [1, 0, 2, 0], np.eye(4)), comp(0.4, [5, 0, 5, 0], np.eye(4))]
    X = gm_estimate(c)
    assert X.shape == (2, 4) and np.allclose(X[0], X[1])


def test_expected_number_unbiased_and_count_improves_with_pd():
    # The PHD's total weight estimates the number of targets without bias; the
    # per-step count (weights > 0.5) is noisier, mainly after a missed detection
    # (weight drops to (1 - Pd) w) and for a step after each birth.
    truth, births = birth_death_scenario()
    res = {}
    for Pd in (0.9, 0.999):
        a = np.array([run_phd(truth, births, Pd=Pd, seed=s) for s in range(5)])
        res[Pd] = (np.mean(a[:, :, 0] == a[:, :, 1]), np.mean(a[:, :, 3] - a[:, :, 1]), a[:, :, 2].mean())
    for Pd, (right, bias, g) in res.items():
        assert abs(bias) < 0.15, (Pd, bias)
        assert right > 0.5, (Pd, right)
    assert res[0.999][0] > res[0.9][0] and res[0.999][2] < res[0.9][2]
