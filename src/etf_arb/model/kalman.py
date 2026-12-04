from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from etf_arb.config import BasketConfig, FilterConfig
from etf_arb.data.align import AlignedMarketData
from etf_arb.model.covariance import OnlineEwmaShrinkage


@dataclass
class FilterOutput:
    fair_nav: np.ndarray
    sigma_nav: np.ndarray
    x_hat: np.ndarray
    mean_huber_weight: np.ndarray
    min_huber_weight: np.ndarray


class RobustAsyncKalmanFilter:
    def __init__(
        self,
        n_assets: int,
        init_x: np.ndarray | None = None,
        init_var: float = 1e-6,
        huber_delta: float | None = 2.5,
    ) -> None:
        self.n = n_assets
        self.delta = huber_delta
        self.x = np.zeros(n_assets, dtype=np.float64) if init_x is None else init_x.astype(np.float64, copy=True)
        self.P = np.eye(n_assets, dtype=np.float64) * init_var

    def step(
        self,
        y_obs: np.ndarray,
        active_idx: np.ndarray,
        Q: np.ndarray,
        R_diag: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_pred = self.x
        P_pred = self.P + Q

        if len(active_idx) == 0:
            self.x = x_pred
            self.P = 0.5 * (P_pred + P_pred.T)
            return self.x, self.P, np.empty(0, dtype=np.float64)

        P_H_T = P_pred[:, active_idx]
        P_sub = P_pred[np.ix_(active_idx, active_idx)]
        innov = y_obs - x_pred[active_idx]

        if self.delta is not None and np.isfinite(self.delta):
            std_innov = np.sqrt(np.maximum(np.diag(P_sub) + R_diag, 1e-16))
            z = np.abs(innov) / std_innov
            weights = np.where(z <= self.delta, 1.0, self.delta / np.maximum(z, 1e-12))
        else:
            weights = np.ones(len(active_idx), dtype=np.float64)

        S = P_sub + np.diag(R_diag / weights)
        K = np.linalg.solve(S.T, P_H_T.T).T

        self.x = x_pred + K @ innov
        P_post = P_pred - K @ P_H_T.T
        self.P = 0.5 * (P_post + P_post.T)
        return self.x, self.P, weights


def _initial_cov_sec(basket: BasketConfig) -> np.ndarray:
    sec_per_year = 252.0 * 23400.0
    vols = np.array([c.ann_vol for c in basket.constituents], dtype=np.float64)
    corr = np.full((basket.n_assets, basket.n_assets), 0.45, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    return (np.outer(vols, vols) * corr) / sec_per_year


def run_kalman_filter(
    data: AlignedMarketData,
    basket: BasketConfig,
    cfg: FilterConfig,
    robust: bool = True,
) -> FilterOutput:
    t_len, n_assets = data.obs_log_prices.shape
    share_w = basket.share_weights
    init_x = np.log(basket.init_prices)

    first_valid = np.where(data.obs_mask[0])[0]
    if len(first_valid) > 0:
        init_x[first_valid] = data.obs_log_prices[0, first_valid]

    delta = cfg.huber_delta if robust else None
    kf = RobustAsyncKalmanFilter(
        n_assets=n_assets,
        init_x=init_x,
        init_var=cfg.init_cov_var,
        huber_delta=delta,
    )
    cov_est = OnlineEwmaShrinkage(
        init_cov_sec=_initial_cov_sec(basket),
        halflife_sec=cfg.ewma_halflife_sec,
        dt_sec=data.dt_sec,
        min_shrinkage=cfg.min_shrinkage,
        target=cfg.shrinkage_target,
    )

    fair_nav = np.empty(t_len, dtype=np.float64)
    sigma_nav = np.empty(t_len, dtype=np.float64)
    x_hat = np.empty((t_len, n_assets), dtype=np.float64)
    mean_w = np.ones(t_len, dtype=np.float64)
    min_w = np.ones(t_len, dtype=np.float64)

    prev_session = data.session_ids[0]
    noise_scale_sq = cfg.spread_noise_scale**2

    for t in range(t_len):
        sess = data.session_ids[t]
        if sess != prev_session:
            # Overnight variance expansion allows first liquid ticks at open to re-anchor stale names.
            kf.P += np.eye(n_assets, dtype=np.float64) * 1e-4
            prev_session = sess

        mask_t = data.obs_mask[t]
        active_idx = np.flatnonzero(mask_t)
        y_obs = data.obs_log_prices[t, active_idx]

        rel_spread = data.const_spreads[t, active_idx] / np.maximum(data.naive_prices[t, active_idx], 1e-6)
        r_diag = np.maximum((rel_spread**2) * noise_scale_sq, 1e-12)

        x_prev = kf.x.copy()
        Q_t = cov_est.q_matrix()
        x_post, P_post, weights = kf.step(y_obs=y_obs, active_idx=active_idx, Q=Q_t, R_diag=r_diag)

        dx = x_post - x_prev
        cov_est.update(dx=dx, obs_mask=mask_t)

        px_est = np.exp(x_post)
        g_t = share_w * px_est
        fair_nav[t] = float(np.sum(g_t))
        sigma_nav[t] = float(np.sqrt(max(float(g_t @ P_post @ g_t), 0.0)))
        x_hat[t] = x_post

        if len(weights) > 0:
            mean_w[t] = float(np.mean(weights))
            min_w[t] = float(np.min(weights))

    return FilterOutput(
        fair_nav=fair_nav,
        sigma_nav=sigma_nav,
        x_hat=x_hat,
        mean_huber_weight=mean_w,
        min_huber_weight=min_w,
    )
