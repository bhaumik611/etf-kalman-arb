from __future__ import annotations

import numpy as np


class OnlineEwmaShrinkage:
    def __init__(
        self,
        init_cov_sec: np.ndarray,
        halflife_sec: float = 300.0,
        dt_sec: float = 1.0,
        min_shrinkage: float = 0.05,
        target: str = "constant_corr",
    ) -> None:
        self.n = init_cov_sec.shape[0]
        self.dt = dt_sec
        self.alpha = 1.0 - np.exp(-np.log(2.0) * dt_sec / halflife_sec)
        self.n_eff = max(2.0 / self.alpha - 1.0, 2.0)
        self.min_shrinkage = min_shrinkage
        self.target = target
        self.cov_raw = init_cov_sec.astype(np.float64, copy=True)
        self.cov_shrunk = self._shrink(self.cov_raw)

    def _shrink(self, S: np.ndarray) -> np.ndarray:
        n = self.n
        diag = np.maximum(np.diag(S), 1e-12)
        if self.target == "constant_corr":
            std = np.sqrt(diag)
            inv_std = 1.0 / std
            corr = (S * inv_std[:, None]) * inv_std[None, :]
            off_diag_sum = np.sum(corr) - np.trace(corr)
            r_bar = float(np.clip(off_diag_sum / (n * (n - 1)), 0.0, 0.90))
            F = np.outer(std, std) * r_bar
            np.fill_diagonal(F, diag)
        else:
            F = np.diag(diag)

        tr_S = float(np.trace(S))
        tr_S2 = float(np.sum(S * S))
        denom = (self.n_eff + 1.0 - 2.0 / n) * max(tr_S2 - (tr_S * tr_S) / n, 1e-24)
        num = (1.0 - 2.0 / n) * tr_S2 + tr_S * tr_S
        rho = float(np.clip(num / denom, self.min_shrinkage, 1.0))

        shrunk = (1.0 - rho) * S + rho * F
        return 0.5 * (shrunk + shrunk.T)

    def update(self, dx: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
        # Missing legs retain prior diagonal variance so unobserved gaps do not collapse Q_t.
        rate_outer = np.outer(dx, dx) / self.dt
        if not np.all(obs_mask):
            missing = ~obs_mask
            diag_prev = np.diag(self.cov_raw)
            rate_outer[missing, missing] += diag_prev[missing]

        self.cov_raw = (1.0 - self.alpha) * self.cov_raw + self.alpha * rate_outer
        self.cov_raw = 0.5 * (self.cov_raw + self.cov_raw.T)
        self.cov_shrunk = self._shrink(self.cov_raw)
        return self.cov_shrunk

    def q_matrix(self) -> np.ndarray:
        return self.cov_shrunk * self.dt
