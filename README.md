# Causal MMM & Budget Optimization Engine

**Author:** Ihsaan Want  
**License:** MIT  
**Stack:** Python 3.12+ · PyMC · ArviZ · SciPy · scikit-learn · Streamlit · Plotly

A Bayesian Marketing Mix Model (MMM), constrained budget optimizer, and local scenario simulator built on **real-world anonymized US retail data** (209 weeks, \$22.58B cumulative sales, \$490.9M paid media spend across 10 channels).

No synthetic target data. No external API keys. All modeling, optimization, and scenario evaluation run locally.

---

## Problem & Approach

Last-click attribution breaks down whenever offline media (TV, radio, print, direct mail) interacts with digital channels (paid search, social, display), or when cookie restrictions prevent user-level tracking.

This repository addresses macro budget allocation using aggregate weekly time-series data:

1. **Incremental Attribution:** Decomposes \$22.58B in weekly retail sales into baseline demand (trend, fiscal seasonality, macroeconomic conditions, retail holidays, promotions) and channel-level media lift across the 8 highest-spend paid channels (99.05% of total paid media spend).
2. **Adstock & Saturation:** Models delayed carryover effects (geometric adstock, `l_max = 8` weeks) and diminishing returns (logistic saturation), distinguishing **Average ROAS** (historical efficiency) from **Marginal ROAS** (return on the next dollar spent).
3. **Constrained Optimization:** Solves for revenue-maximizing weekly spend using `scipy.optimize.minimize` (SLSQP) with scaled decision variables (`u = x / B`), analytic Jacobians, budget-conservation constraints, and configurable channel floor/ceiling guardrails (default ±50% of current spend).
4. **Uncertainty Propagation:** Carries 2,800 PyMC posterior draws through attribution, saturation curves, and budget optimization to report 90% highest-density / credible intervals alongside point estimates.
5. **Local Scenario Engine:** Evaluates plain-English budget reallocations deterministically in Python (`src/strategist.py`), with an optional local Ollama backend (`qwen2.5:3b`) strictly for prose formatting over verified JSON outputs.

---

## Dataset Provenance

- **Source:** Public anonymized US multi-channel retail dataset from [`sibylhe/mmm_stan`](https://github.com/sibylhe/mmm_stan/blob/main/data.csv) (`data/mmm_stan_data.csv`), widely referenced in PyMC-Marketing and Google MMM case studies.
- **Coverage:** 209 weekly observations (`2014-08-03` to `2018-07-29`), 0 missing values.
- **Scale:** \$22.58B total sales (min \$45.3M/wk, mean \$108.1M/wk, peak holiday week \$351.6M/wk) across 599–719 retail stores.
- **Channels Modeled (8 channels, 99.05% of \$490.9M paid spend):**
  - Direct Mail (`mdsp_dm`): \$158.37M
  - Paid Search / SEM (`mdsp_sem`): \$130.86M
  - Print / Newspaper (`mdsp_nsp`): \$53.20M
  - Online Display (`mdsp_on`): \$45.12M
  - TV / Traditional Video (`mdsp_vidtr`): \$35.15M
  - Radio / Audio (`mdsp_audtr`): \$25.62M
  - Paid Social (`mdsp_so`): \$21.32M
  - In-Store Media (`mdsp_inst`): \$16.61M
- **Excluded Low-Materiality Channels:** Digital Audio (`mdsp_auddig`, \$0.80M / 0.16%) and Digital Video (`mdsp_viddig`, \$3.87M / 0.79%) were excluded to reduce weakly identified collinearity.
- **Control Variables:** Consumer Sentiment Index (`me_ics_all`), retail gasoline price (`me_gas_dpg`), active store count (`st_ct`), markdown depth (`mrkdn_pdm`, `mrkdn_valadd_edw`, `va_pub_*`), 15 US retail holiday indicators, fiscal period dummies (`seas_prd_*`, `seas_week_*`), and Fourier seasonality (`n_order = 3`).

---

## Results & Diagnostics

Evaluated on a **strict temporal split**: first 183 weeks for training, last 26 weeks (`2018-02` to `2018-07`) held out for out-of-sample testing. Both models use identical train/test splits and identical control variables.

| Metric | RidgeCV Baseline | Bayesian MMM (PyMC) | Notes |
| --- | ---: | ---: | --- |
| Holdout MAPE (26 weeks) | 30.84% | **29.39%** | +4.7% improvement |
| Holdout RMSE (26 weeks) | \$28.67M | **\$27.28M** | +4.8% improvement |
| Holdout R² (26 weeks) | -0.1651 | **-0.0550** | Structural shift (store count 719 → 599) |
| Max `R-hat` | — | **1.0055** | 4 chains × 700 tune / 700 draws |
| Min Bulk `ESS` | — | **1,883.8** | Strong posterior mixing |
| Divergences | — | **0 / 2,800** | Clean HMC geometry |

### Channel Attribution Summary

| Channel | Adstock (`alpha`) | Saturation (Recent 13w) | Avg ROAS | Marginal ROAS | Share of Media Lift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct Mail | 0.37 | 14.9% | 5.02x | 5.53x | 14.0% |
| Paid Search (SEM) | 0.14 | 22.9% | 7.27x | 7.30x | 16.7% |
| Print / Newspaper | 0.30 | 0.0% | 5.83x | 6.38x | 5.4% |
| Online Display | 0.20 | 46.9% | 27.07x | 23.31x | 21.4% |
| TV / Traditional Video | 0.54 | 12.7% | 19.53x | 20.18x | 12.0% |
| Radio / Audio | 0.36 | 29.3% | 22.68x | 23.26x | 10.2% |
| Paid Social | 0.24 | 30.0% | 25.29x | 25.26x | 9.5% |
| In-Store Media | 0.19 | 8.8% | 37.06x | 37.54x | 10.8% |

> **Important methodological note:** Observed ROAS values from observational weekly data are substantially higher than typical experimental benchmarks (e.g., 15.55x overall model-implied media ROAS). This is a known artifact of observational endogeneity in retail MMM—brands increase media budgets precisely when baseline demand is highest. In a production enterprise setting, these priors must be calibrated against randomized geo-lift or holdout experiments before acting on large reallocations.

### Budget-Neutral Optimization (Recent 13-Week Baseline)

Holding total weekly spend constant under ±50% per-channel guardrails, the SLSQP optimizer projects a shift from lower-marginal-return channels (Direct Mail, Paid Search) toward higher-marginal-return channels (Online Display, Paid Social, Radio, TV, In-Store):

- **Projected Weekly Incremental Revenue Lift:** +\$5.96M/wk (+22.48%)
- **90% Credible Interval:** [+\$0.18M, +\$10.83M]/wk
- **Implied Overall Media ROAS:** 15.55x → 19.05x

---

## Repository Structure

```text
causal-mmm-strategist/
├── app.py                      # 4-tab Streamlit + Plotly executive dashboard
├── data/
│   └── mmm_stan_data.csv       # 209-week public US retail dataset
├── artifacts/                  # Precomputed posterior & validation outputs
│   ├── mmm_summary.json
│   ├── model_comparison.csv
│   ├── posterior_draws.npz
│   └── weekly_contributions.csv
├── src/
│   ├── transforms.py           # Geometric adstock, logistic saturation, marginal ROAS
│   ├── baseline.py             # Temporal RidgeCV benchmark
│   ├── train_mmm.py            # Offline PyMC Bayesian MMM pipeline
│   ├── optimizer.py            # Scaled SLSQP constrained budget optimizer
│   └── strategist.py           # Deterministic scenario engine + optional Ollama backend
├── tests/
│   └── test_mmm_pipeline.py    # 14 unit & artifact schema tests
├── .github/workflows/ci.yml    # GitHub Actions CI pipeline
├── requirements.txt
├── LICENSE                     # MIT License
└── README.md
```

---

## Usage

### Run the Interactive Dashboard

```bash
conda activate pyenv
streamlit run app.py
```

Precomputed artifacts are tracked in `artifacts/`, so the dashboard starts in under a second with low memory overhead (~250 MB RAM) and requires no retraining at startup.

### Re-train the Bayesian MMM

```bash
python -m src.train_mmm
```

Use `--quick` for a fast smoke test (`draws=250, tune=250`), or override `--chains`, `--draws`, and `--tune` directly. On an Apple Silicon M2 (8 GB RAM), the default 4-chain run (`700 tune / 700 draws`) finishes in under 15 seconds.

### Run Tests

```bash
python -m unittest discover -s tests -v
```

### Optional Local Narration Backend (Ollama)

By default, the scenario simulator uses the deterministic Python engine so it works offline and on free cloud hosting with zero external dependencies. If you prefer local natural-language summaries via Ollama:

```bash
ollama pull qwen2.5:3b
ollama serve
```

Toggle **Local Ollama (`qwen2.5:3b`)** in the dashboard sidebar. If Ollama is unreachable, the app falls back to the deterministic engine automatically.

---

## Honest Limitations

1. **Observational vs. Experimental Identification:** Without randomized geo-holdouts, correlational time-series models cannot eliminate endogeneity between media spend and seasonal demand. Negative holdout R² on the 2018 window also reflects a structural retail regime shift (store count contracted from 719 to 599 over four years) and an additive target specification on a 7.8× seasonal swing.
2. **Next Production Upgrade:** A multiplicative (log-sales) likelihood with time-varying intercepts and geo-lift-calibrated priors on `beta` would further tighten holdout calibration and eliminate ROAS inflation.
3. **Extrapolation Risk:** Logistic saturation curves become unreliable outside historical spend support; optimization guardrails are intentionally bounded at ±50% by default.
4. **Macro Scope:** Weekly aggregate MMM informs cross-channel budget allocation, not individual customer targeting or creative-level testing.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Ihsaan Want.
