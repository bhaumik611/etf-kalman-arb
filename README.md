# Synthetic ETF Fair-Value Estimator & Basket Arbitrage Simulator

A real-time synthetic NAV estimator and cost-aware basket arbitrage simulator for `XLK` (top 15 equity constituents + `SPY` residual hedge, $N = 16$). Built around point-in-time Polars alignment, online EWMA covariance with OAS/Ledoit-Wolf shrinkage, a Huber-robust asynchronous Kalman filter, and a latency-aware execution simulator.

## Architecture

1. **Point-in-Time Alignment (`src/etf_arb/data/align.py`)**
   Buckets asynchronous raw ticks onto a uniform discrete grid (`1s`) using ceiling timestamps `((ts + dt - 1) // dt) * dt` so intra-second prints never leak backward. Trade observations remain un-filled (`NaN` + binary mask $m_{i,t} \in \{0,1\}$) for the filter; forward-filled last trades are kept solely for the Naive iNAV baseline.
2. **Online Shrinkage Covariance (`src/etf_arb/model/covariance.py`)**
   Maintains a non-stationary EWMA return covariance matrix ($\tau_{1/2} = 300\text{ s}$) with missing-leg diagonal variance preservation and Oracle Approximating Shrinkage toward a constant-correlation target so $\mathbf{Q}_t = \Delta t \cdot \hat{\boldsymbol{\Sigma}}_t$ stays strictly SPD across volatility regime shifts.
3. **Huber-Robust Asynchronous Kalman Filter (`src/etf_arb/model/kalman.py`)**
   Estimates latent synchronous log-prices $\mathbf{x}_t \in \mathbb{R}^{16}$ using only active legs $\mathbf{H}_t$, propagating correlated moves to stale constituents via $\mathbf{P}_{t|t-1}\mathbf{H}_t^\top$ while dynamically inflating $\mathbf{R}_t$ with Huber weights $w_{i,t} = \min(1, \delta / |z_{i,t}|)$ ($\delta = 2.5$). Reconstructs $\hat{S}_{\text{Kalman}}(t) = \sum w_i \exp(\hat{x}_{i,t|t})$ and fair-value uncertainty $\sigma_{\text{NAV}}(t) = \sqrt{\mathbf{g}_t^\top \mathbf{P}_{t|t} \mathbf{g}_t}$.
   - **Benchmark latency:** **17.49 µs** mean (`20.17 µs` p99) per step on laptop CPU ($N=16$, 129,612 steps).
4. **Arbitrage Band & Execution Simulator (`src/etf_arb/sim/engine.py`)**
   Computes exact round-trip friction $\Theta_t = \frac{1}{2} s_{\text{ETF}}(t) + \frac{1}{2}\sum w_i s_i(t) + C_{\text{fee}}$, enters only when $|M_t| > \Theta_t + \gamma \sigma_{\text{NAV}}(t)$, unwinds on reversion inside $\pm 0.25\,\Theta_t$ (or EOD forced close), and evaluates execution slippage at delay $\tau$ via Polars `join_asof` on live millisecond quotes.

---

## Empirical Results (12 Sessions, 129,612 1-Second Steps)

### 1. Fair-Value Prediction RMSE (`$`) vs Future `XLK` Mid

| Horizon | Naive iNAV | Standard Kalman | Huber Kalman |
| --- | ---: | ---: | ---: |
| `+0 s` | `0.0575` | `0.0609` | **`0.0493`** |
| `+1 s` | `0.0617` | `0.0649` | **`0.0541`** |
| `+5 s` | `0.0766` | `0.0792` | **`0.0705`** |
| `+15 s` | `0.1048` | `0.1066` | **`0.1006`** |

Non-robust `Standard Kalman` degrades slightly below `Naive iNAV` because fat-tailed outlier prints contaminate the online EWMA covariance matrix $\mathbf{Q}_t$. Huber downweighting rejects the spikes and cuts `+0 s` RMSE by **14.3%** vs Naive.

![Fair-Value RMSE and Stress Tracking](reports/figures/fig1_fair_value_rmse.png)

### 2. Ablation Matrix (`10 ms` Execution Latency, `gamma = 1.5`)

| Variant | Sharpe | Sortino | Net PnL (bps) | Max DD (bps) | Turnover | Trades | Win Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive iNAV | `-97.31` | `-64.39` | `-3131.8` | `-3139.4` | `35,108x` | `8,726` | `33.6%` |
| Standard Kalman | `-94.53` | `-63.02` | `-3039.7` | `-3055.0` | `35,368x` | `8,791` | `33.7%` |
| Huber Kalman | `-85.21` | `-58.92` | `-2682.3` | `-2697.5` | `34,713x` | `8,628` | `34.6%` |
| **Huber + Deadband** | **`45.51`** | **`51.47`** | **`+842.4`** | **`-82.6`** | `4,923x` | **`1,222`** | **`61.5%`** |

Filtering alone is insufficient when $|M_t|$ hovers near $\Theta_t$ due to estimation variance. Adding the $\gamma \sigma_{\text{NAV}}(t)$ deadband eliminates ~86% of noise-driven churn and turns the strategy profitable.

![Ablation Equity Curves](reports/figures/fig2_ablation_equity.png)

### 3. Latency Decay Curve (`Huber + Deadband`)

| Execution Latency | Net Sharpe | Net PnL (bps) | Trades |
| --- | ---: | ---: | ---: |
| `0 ms` | `46.50` | `+870.8` | `1,222` |
| `10 ms` | `45.51` | `+842.4` | `1,222` |
| `100 ms` | `37.31` | `+649.8` | `1,222` |
| `1000 ms` | `-32.89` | `-475.1` | `1,222` |
| `60000 ms` | `-100.83` | `-2850.2` | `1,222` |

Alpha crosses zero between `100 ms` and `1 s` as faster AP desks close dislocations before delayed orders arrive.

![Latency Decay Curve](reports/figures/fig3_latency_decay.png)

### 4. Stress-Regime Breakdown (Net PnL in bps)

| Regime | Naive iNAV | Standard Kalman | Huber + Deadband | Min Huber Weight |
| --- | ---: | ---: | ---: | ---: |
| `normal` | `-1362.5` | `-1272.8` | **`+792.7`** | `0.007` |
| `cpi` | `-366.4` | `-361.7` | **`+56.9`** | `0.018` |
| `fomc` | `-596.8` | `-629.7` | **`+85.5`** | `0.014` |
| `earnings_gap` | `-806.0` | `-775.5` | **`-92.7`** | `0.010` |

![Regime Breakdown](reports/figures/fig4_stress_regimes.png)

---

## Failure Modes & Production Extensions

1. **Single-Stock Halts (`earnings_gap` loss of `-92.7 bps`)**:
   When a large-weight constituent (e.g., `NVDA` at 13% weight) halts and gaps while `XLK` continues trading, the ETF reprices the expected halt resolution immediately while the halted constituent produces `m_{i,t} = 0`. Even with Huber protection, the Kalman filter interprets part of the ETF's jump as ETF mispricing relative to the stale pre-halt latent state of `NVDA`.
   *Fix:* Introduce an explicit LULD/halt state flag: set `R_{ii}` to $\infty$ (drop from $\mathbf{H}_t$), inject a jump variance $\sigma_{\text{halt}}^2$ into `Q_{ii}` (or infer `NVDA`'s implied price directly from `(P_ETF - sum_{j != i} w_j P_j) / w_i`), and gate execution whenever any constituent with weight $> 2\%$ is halted.
2. **Opening / Closing Auction Imbalances (09:30–09:35 and 15:50–16:00 ET)**:
   During primary-exchange opening delays or MOC imbalance publication windows, lit quotes widen artificially or drop out while ETF continuous trading stays active.
   *Fix:* Modify $\mathbf{H}_t$ by masking out names in auction/SSR states and scaling $\mathbf{R}_t$ by an intraday U-shaped spread-dispersion multiplier; incorporate NASDAQ/NYSE auction imbalance indicators as auxiliary observation rows in $\mathbf{y}_t$ when crossing auction windows.
3. **Basis Risk in the `SPY` Residual Proxy**:
   Using `SPY` to hedge the remaining 24.5% of `XLK` weights breaks down during pure tech-vs-broad-market rotations (e.g., semiconductors rallying while financials/energy sell off), introducing unmodeled residual factor drift in $M_t$.

---

## Quickstart

```bash
uv venv .venv && uv pip install polars matplotlib pytest numpy scipy

# Run unit tests
.venv/bin/pytest -v

# Reproduce all 4 experiments and generate reports/summary.json + figures
PYTHONPATH=src .venv/bin/python scripts/run_experiments.py

# Optional: pull real historical bars (Alpaca / Polygon / Databento) to Parquet
export ALPACA_API_KEY=... ALPACA_SECRET_KEY=...
PYTHONPATH=src .venv/bin/python scripts/fetch_data.py --source alpaca --out data/xlk_real.parquet
PYTHONPATH=src .venv/bin/python scripts/run_experiments.py --parquet data/xlk_real.parquet
```
# etf-kalman-arb
