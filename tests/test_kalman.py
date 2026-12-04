import numpy as np

from etf_arb.model.kalman import RobustAsyncKalmanFilter


def test_cross_covariance_updates_stale_leg() -> None:
    kf = RobustAsyncKalmanFilter(n_assets=2, init_x=np.array([0.0, 0.0]), init_var=1e-7, huber_delta=2.5)
    Q = np.array([[1e-5, 0.8e-5], [0.8e-5, 1e-5]])
    R_diag = np.array([1e-7])

    # Only asset 0 trades and moves up +50 bps; asset 1 is silent
    x_post, _, w = kf.step(y_obs=np.array([0.005]), active_idx=np.array([0]), Q=Q, R_diag=R_diag)
    assert len(w) == 1
    assert x_post[0] > 0.004
    assert x_post[1] > 0.003


def test_huber_downweights_outlier_and_protects_state() -> None:
    Q = np.array([[1e-8, 0.7e-8], [0.7e-8, 1e-8]])
    R_diag = np.array([3e-8])

    kf_std = RobustAsyncKalmanFilter(n_assets=2, init_x=np.zeros(2), init_var=1e-8, huber_delta=None)
    kf_hub = RobustAsyncKalmanFilter(n_assets=2, init_x=np.zeros(2), init_var=1e-8, huber_delta=2.5)

    outlier_y = np.array([0.015])  # ~65-sigma bad tick
    x_std, P_std, w_std = kf_std.step(outlier_y, np.array([0]), Q, R_diag)
    x_hub, P_hub, w_hub = kf_hub.step(outlier_y, np.array([0]), Q, R_diag)

    assert np.isclose(w_std[0], 1.0)
    assert w_hub[0] < 0.05
    assert abs(x_hub[0]) < 0.20 * abs(x_std[0])
    assert abs(x_hub[1]) < 0.20 * abs(x_std[1])
    assert P_hub[0, 0] > P_std[0, 0]


def test_all_missing_grows_uncertainty() -> None:
    kf = RobustAsyncKalmanFilter(n_assets=2, init_x=np.zeros(2), init_var=1e-6, huber_delta=2.5)
    Q = np.eye(2) * 1e-5
    p0 = kf.P[0, 0]
    _, P_next, w = kf.step(np.empty(0), np.empty(0, dtype=np.int64), Q, np.empty(0))
    assert len(w) == 0
    assert np.isclose(P_next[0, 0], p0 + 1e-5)
