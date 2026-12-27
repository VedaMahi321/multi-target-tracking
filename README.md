# Multi-target tracking

[![checks](https://github.com/VedaMahi321/multi-target-tracking/actions/workflows/checks.yml/badge.svg)](https://github.com/VedaMahi321/multi-target-tracking/actions/workflows/checks.yml)

The building blocks of a tracker that follows several targets through missed detections and clutter: the Kalman
filter and its steady-state alpha-beta form, optimal assignment, the GOSPA error metric, the probabilistic data
association filter (PDAF), joint probabilistic data association (JPDA), M-of-N track confirmation and a Gaussian-mixture PHD filter for an
unknown, changing number of targets. Each block is
written from its textbook definition and checked against a closed form, a brute-force search or a hand-written case.
The checks run twice, in Python ([mtt/core.py](mtt/core.py), [tests/test_mtt.py](tests/test_mtt.py)) and
independently in base MATLAB ([matlab/check_mtt.m](matlab/check_mtt.m)).

Model: state [x, vx, y, vy], nearly constant velocity with piecewise-constant white acceleration of variance q,
position measurements with noise R = r I, detection probability Pd, Poisson clutter of density lambda per square
metre, elliptic gates of chi-square size g2.

## Install

```
pip install git+https://github.com/VedaMahi321/multi-target-tracking
```

Then `import mtt`. To run the tests from a clone: `pip install -e .[test]` and `python -m pytest`.
MATLAB: `cd matlab; check_mtt`.

## What is checked

| Block | Check | Result |
|---|---|---|
| Kalman filter | Mean NEES and NIS over 300 runs x 30 scans against their chi-square means (4 and 2) | 4.03 / 1.99 (Python), 4.01 / 1.98 (MATLAB) |
| Steady state | Riccati iteration against the closed-form alpha-beta gains (Kalata), three (T, q, r) cases | equal to 1e-9 or better |
| Assignment | Own Hungarian (shortest augmenting path) against brute force, 300 rectangular matrices up to 6 x 6; MATLAB: `matchpairs` against `perms` | equal |
| GOSPA (alpha = 2) | Assignment form against exhaustive search over partial assignments; one miss costs c / 2^(1/p); far estimate = one miss + one false; triangle inequality | equal to 1e-9 |
| Gate | Fraction of Gaussian innovations inside the gate against the chi-square(2) CDF 1 - exp(-g2/2), 200,000 samples | within 0.004 |
| PDAF | With Pd = 1 and no clutter it is the Kalman update exactly; weights sum to 1; updated covariance never below the Kalman one | equal to 1e-8 |
| PDAF in clutter | Single target, Pd 0.9, clutter 0.01 per m^2, 150 runs of 50 scans: runs that end more than 5 m off | PDAF 14% vs nearest neighbour 68% |
| JPDA | One target equals PDA; two targets and two measurements against the seven joint events written out by hand; targets with separate gates equal two independent PDAFs | equal |
| M-of-N | Monte Carlo confirmation probability against the binomial tail P(Bin(N, Pd) >= M) | within 4 sigma |
| GM-PHD | One component, Pd = 1, no clutter equals the Kalman update; with no measurement the weight becomes (1 - Pd) w; prediction weight = ps W + birth weight; isolated detections without clutter add exactly one target each; merging keeps weight, mean and second moment | equal to 1e-12 |

## GNN against JPDA

[examples/compare_trackers.py](examples/compare_trackers.py): two targets that cross near scan 20, the number of
targets known and both tracks started at the truth, 40 runs per row, gate g2 = 9.21 (99%).

| Half gap at start | Clutter per m^2 | Pd | Tracker | Mean GOSPA [m] | Runs with final GOSPA above 5 m |
|---|---|---|---|---|---|
| 5 m | 2e-3 | 0.9 | GNN | 2.81 | 0.28 |
| 5 m | 2e-3 | 0.9 | JPDA | 1.78 | 0.03 |
| 5 m | 5e-3 | 0.8 | GNN | 5.66 | 0.75 |
| 5 m | 5e-3 | 0.8 | JPDA | 2.33 | 0.12 |
| 3 m | 5e-3 | 0.8 | GNN | 5.56 | 0.68 |
| 3 m | 5e-3 | 0.8 | JPDA | 2.58 | 0.12 |

![GOSPA over time](docs/gospa.png)

The GNN error grows from the first scans, well before the crossing: most of its loss comes from taking a clutter
point as the target, not from confusing the two targets. These runs leave out track birth and death (the number of
targets is known), so they compare data association only.

## GM-PHD with births and deaths

[mtt/phd.py](mtt/phd.py) follows Vo and Ma (2006): survival ps = 0.99, birth components of weight 0.03 at the four
known entry points, pruning below 1e-5, merging within Mahalanobis distance^2 4, estimates from components with
weight above 0.5. Four targets appear at scans 0, 10, 20, 35 and leave at 45, 50, 60, 60, with clutter 1e-3 per m^2
over 120 m x 120 m (about 14 clutter points a scan). 10 runs of 60 scans:

| Pd | Count right | Count low | Count high | Mean GOSPA [m] | Mean of (sum of weights - true number) | Its std |
|---|---|---|---|---|---|---|
| 0.9 | 58% | 32% | 10% | 4.33 | +0.05 | 0.66 |
| 0.98 | 74% | 15% | 12% | 3.19 | +0.06 | 0.52 |
| 0.999 | 78% | 10% | 13% | 2.93 | +0.09 | 0.47 |

The total weight estimates the number of targets with almost no bias, but the count at a single scan is noisy: one
missed detection drops a target's weight to (1 - Pd) w, below the 0.5 extraction threshold, and a new target needs
about one scan to build its weight. This is the known weakness of the PHD's cardinality estimate that the cardinalised
PHD and labelled random-finite-set filters address.

## Limits

Linear Gaussian models only, no track initiation from data (the PHD uses known birth points), no multiple-hypothesis
tracking, no cardinalised PHD or labelled filters, the PHD gives no track identities, and JPDA enumerates every joint event, which grows quickly with the number of targets sharing
measurements. Simulation only.

## References

- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001.
- Y. Bar-Shalom, P. Willett, X. Tian, *Tracking and Data Fusion*, YBS Publishing, 2011.
- P. R. Kalata, "The tracking index: a generalized parameter for alpha-beta and alpha-beta-gamma target trackers",
  IEEE Trans. Aerospace and Electronic Systems, 20(2), 1984.
- A. S. Rahmathullah, A. F. Garcia-Fernandez, L. Svensson, "Generalized optimal sub-pattern assignment metric",
  FUSION 2017.
- B.-N. Vo, W.-K. Ma, "The Gaussian mixture probability hypothesis density filter", IEEE Trans. Signal Processing,
  54(11), 2006.
- H. W. Kuhn, "The Hungarian method for the assignment problem", Naval Research Logistics Quarterly, 2(1-2), 1955.

## Licence

MIT.
