import numpy as np

from etf_arb.model.covariance import OnlineEwmaShrinkage


def test_ewma_shrinkage_stays_spd_and_adapts() -> None:
    init_cov = np.array([[1e-6, 0.5e-6], [0.5e-6, 1e-6]])
    est = OnlineEwmaShrinkage(init_cov, halflife_sec=20.0, dt_sec=1.0, min_shrinkage=0.05)

    for _ in range(40):
        cov = est.update(np.array([3e-3, 3e-3]), np.array([True, True]))

    assert np.allclose(cov, cov.T)
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals > 0.0)
    assert cov[0, 0] > init_cov[0, 0]


def test_ewma_preserves_missing_leg_variance() -> None:
    init_cov = np.array([[1e-6, 0.5e-6], [0.5e-6, 2e-6]])
    est = OnlineEwmaShrinkage(init_cov, halflife_sec=10.0, dt_sec=1.0, min_shrinkage=0.05)

    for _ in range(50):
        cov = est.update(np.array([1e-3, 0.0]), np.array([True, False]))

    assert cov[1, 1] > 1.5e-6
