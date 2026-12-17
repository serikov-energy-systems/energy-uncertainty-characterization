import numpy as np, pandas as pd
from scipy import stats
from uqchar import forecast_error as fe, bayes, regimes, sampling, expert


def test_nig_recovers_known_parameters():
    rng = np.random.default_rng(1)
    h = rng.integers(1, 15, 4000).astype(float)
    y = 0.03 * h + 0.2 * np.sqrt(h) * rng.standard_normal(h.size)
    post = bayes.NIG.weak_prior().update(y, h)
    assert abs(post.m - 0.03) < 0.005
    assert abs(post.sigma_mean() - 0.2) < 0.01


def test_nig_sequential_equals_batch():
    rng = np.random.default_rng(2)
    h = rng.integers(1, 10, 200).astype(float); y = rng.standard_normal(200) * np.sqrt(h)
    a = bayes.NIG.weak_prior().update(y, h)
    b = bayes.NIG.weak_prior().update(y[:80], h[:80]).update(y[80:], h[80:])
    assert np.allclose([a.m, a.v, a.a, a.b], [b.m, b.v, b.a, b.b])


def test_predictive_coverage_on_synthetic_data():
    rng = np.random.default_rng(3)
    h = rng.integers(1, 12, 300).astype(float); y = 0.15 * np.sqrt(h) * rng.standard_normal(300)
    post = bayes.NIG.weak_prior().update(y[:150], h[:150])
    inside = [post.predictive_interval(hh, 0.8)[0] <= yy <= post.predictive_interval(hh, 0.8)[1]
              for yy, hh in zip(y[150:], h[150:])]
    assert 0.72 < np.mean(inside) < 0.88


def test_family_comparison_prefers_t_for_heavy_tails():
    z = stats.t.rvs(df=3, size=3000, random_state=4)
    assert fe.compare_families(z).iloc[0]["family"] == "t"
    z = np.random.default_rng(5).standard_normal(3000)
    assert fe.compare_families(z, ("normal", "t")).iloc[0]["family"] in ("normal", "t")
    f = fe.fit_family(z, "normal")
    p = fe.pit(z, f)
    assert stats.kstest(p, "uniform").pvalue > 0.01


def test_hmm_finds_two_regimes_and_bic_selects_two():
    rng = np.random.default_rng(6)
    s, x = 0, []
    for _ in range(600):
        if rng.random() < (0.03 if s == 0 else 0.06):
            s = 1 - s
        x.append(rng.normal([2.5, 4.5][s], [0.15, 0.3][s]))
    x = np.array(x)
    models, best = regimes.select_k(x, ks=(1, 2, 3), seed=0)
    assert best.k == 2
    assert np.allclose(best.means, [2.5, 4.5], atol=0.2)
    assert np.allclose(best.stationary(), [2 / 3, 1 / 3], atol=0.12)


def test_hmm_stable_over_seeds():
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.normal(2.5, .15, 200), rng.normal(4.5, .3, 100), rng.normal(2.5, .15, 200)])
    means = [regimes.fit_hmm(x, 2, seed=s).means for s in (0, 100, 200)]
    assert np.allclose(means[0], means[1], atol=0.05) and np.allclose(means[0], means[2], atol=0.05)


def test_simulation_matches_stationary_mixture():
    rng = np.random.default_rng(8)
    x = np.concatenate([rng.normal(2.5, .1, 300), rng.normal(4.5, .1, 150), rng.normal(2.5, .1, 300)])
    m = regimes.fit_hmm(x, 2, seed=0)
    sim = regimes.simulate_level(m, m.stationary(), 300, 4000, seed=1)
    lo, hi = np.exp(2.5), np.exp(4.5)
    assert sim.min() > lo * 0.9 and sim.max() < hi * 1.1
    assert np.median(sim) < 40 < sim.max()


def test_iman_conover_keeps_marginals_and_imposes_correlation():
    m = {"a": stats.lognorm(0.4), "b": stats.uniform(0, 5), "c": stats.norm(10, 2)}
    corr = pd.DataFrame([[1, .7, 0], [.7, 1, 0], [0, 0, 1]], index=m, columns=m)
    s = sampling.sample(m, 2000, corr, seed=0)
    assert abs(stats.spearmanr(s.a, s.b)[0] - 0.7) < 0.06
    assert abs(stats.spearmanr(s.a, s.c)[0]) < 0.08
    u = sampling.sample(m, 2000, None, seed=0)
    assert np.allclose(np.sort(u.a), np.sort(s.a))      # the marginal sample is only reordered


def test_expert_marginals_ranges():
    base = {k: 100.0 for k in expert.RELATIVE} | {"co2_price": 80.0, "wacc": 0.07}
    m = expert.expert_marginals(base)
    assert m["gas_price"].ppf(0) == 50 and m["gas_price"].ppf(1) == 150


def test_ou_hmm_recovers_reversion_and_regimes():
    rng = np.random.default_rng(9)
    n, kappa, mu = 1500, 0.03, 3.4
    x = np.empty(n); x[0] = mu; s = 0
    for t in range(n - 1):
        if rng.random() < (0.02 if s == 0 else 0.08):
            s = 1 - s
        x[t + 1] = x[t] + kappa * (mu - x[t]) + rng.normal(0, [0.03, 0.15][s])
    m, models, e = regimes.fit_ou_hmm(x, ks=(1, 2, 3))
    assert abs(m.kappa - kappa) < 0.02 and abs(m.mu - mu) < 0.3
    assert m.regimes.k == 2
    assert np.allclose(m.regimes.sds, [0.03, 0.15], atol=0.02)
    sim = regimes.simulate_ou_level(m, mu, m.regimes.stationary(), 600, 3000, seed=1)
    assert 0.6 * np.exp(mu) < np.median(sim) < 1.6 * np.exp(mu)
