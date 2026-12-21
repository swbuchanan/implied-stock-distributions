# SPX Option-Implied Probability Distributions

**What probability distribution for the future S&P 500 is embedded in SPX option prices, how well does it describe what actually happened, and does a simple pricing-kernel model close the gap?**

Fourteen years of daily SPX option chains at maturities near 30, 60 and 90 days.
Forwards and discount factors come from put–call parity.
Densities come from the Breeden–Litzenberger relation applied to a shape-constrained (Fengler-style) call-price spline.
Forecasts are scored with the continuous ranked probability score (CRPS) against realised Cboe SET settlement values.
Finally, the risk-neutral densities are tilted toward physical ones under a CRRA pricing kernel.

> **Status.** The analysis was reworked in 2026 and reviewed in November 2026; see [`docs/review-2026-11.md`](docs/review-2026-11.md) for what changed and what is still open.
> The earlier version, whose headline result did not hold up, is archived on the `archive/main-2026-11-14` branch.

## Results

From the last full run of `notebooks/02_project.ipynb` on the licensed data: 6,794 chains, which resolve against only **170 distinct expirations**.

|                              | Mean relative CRPS | Skill vs. lognormal benchmark |
| ---------------------------- | ------------------ | ----------------------------- |
| Shape-constrained            | 0.03278            | 4.8%                          |
| IV smoothing                 | 0.03313            | 3.8%                          |
| Lognormal at ATM implied vol | 0.03442            | —                             |

How to read it:

- Both option-implied densities beat a lognormal at the at-the-money volatility, which has no skew; the smile carries real information.
- The shape-constrained fit beats the implied-volatility baseline by about 1% of the score.
  The block bootstrap over expirations puts the difference at 0.00036 with a 95% interval of [0.00023, 0.00048], conditional on independent expiration months.
  Adjacent months can share path increments.
- The CRRA tilt is not identified: the best risk aversion is about 1.6, but the 95% interval covers the whole grid from 0 to 5.
  The synthetic demo's interval also covers the whole grid, which points to CRPS as the estimator rather than the data, though the demo's gamma check is not a clean known-truth test (see section 3.5 of the [review](docs/review-2026-11.md)).

- The historical 30-day panel reported a mean PIT of 0.529, 9.9% of outcomes in the lowest decile and KS p = 0.10.
  Even consecutive 30-day forecasts can overlap.
  All three horizons need a licensed rerun to establish overlap counts and interpret calibration.

The conclusion cell of the notebook renders these numbers from the results it has just computed.
Cells changed since that run still show its output and say so.

## Run it without any data

The raw vendor chains are licensed and not redistributed here.
A synthetic generator stands in for them: chains priced in closed form from a lognormal mixture, with SPX-like strike ladders, bid–ask spreads, tick rounding and stale quotes, and one outcome per expiration drawn from a CRRA tilt, at a known gamma, of one of that expiration's true densities.
Only that one chain's density is an exact tilt of the outcome distribution, so the demo's gamma estimate and its calibration tests, pooled over every chain, are confounded by forecast misspecification.

```bash
uv sync
uv run pytest
uv run python -m implied_stock_distributions.demo
```

The demo takes under two minutes.
It runs the whole pipeline on synthetic chains, choosing the roughness penalty by the same cross-validation as the notebook, and prints the paired scores, the baseline's smile diagnostics, the interval audit, the calibration tests and the estimated gamma against the one used to draw the outcomes.
It writes `figures/synthetic_demo.png`:

![Synthetic demonstration](figures/synthetic_demo.png)

Because the truth is known there, the demo can measure what the real data cannot.
The shape-constrained fit's mean CRPS is indistinguishable from the true density's.
Its median L¹ distance from the true density is 0.04 against 0.11 for the implied-volatility baseline.
The baseline's fits are bad on a large share of chains, not occasionally: its smile has a median of 12 knots at 30 days, and more than 10% negative mass is clipped on 45% of chains, which pushes its mean distance to twelve times the constrained fit's.

To use simulated data in the analysis notebook, start a fresh Jupyter server with the dataset selected in its environment.

```bash
uv run python -m implied_stock_distributions.synthetic
ISD_DATASET=synthetic uv run jupyter lab notebooks/02_project.ipynb
```

The generator writes to `data/synthetic/`.
Use `--out` for a separate empty directory or a previous synthetic build.
The analysis uses the default root and skips external comparisons on simulated data.

## Running on the real data

You need daily SPX option-chain CSVs at `data/raw/SPX/<year>/*.csv`, with columns `OptionKey`, `Symbol`, `DataDate`, `ExpirationDate`, `PutCall`, `StrikePrice`, `BidPrice`, `AskPrice`, `BidSize`, `AskSize`, `LastPrice`, `Volume`, `OpenInterest` and `UnderlyingPrice`.
Start a fresh server with the licensed dataset selected.

```bash
ISD_DATASET=licensed uv run jupyter lab notebooks/01_processing.ipynb
```

Run the processing notebook first.
It writes monthly Parquet files to a new build in `data/licensed/`, downloads fresh Cboe SET values and publishes the manifest when complete.
Then run `notebooks/02_project.ipynb` in that server.
Restart the server and kernel when changing datasets.

Each dataset's `manifest.json` identifies the current build, its source and settlement convention, date ranges, settings, code fingerprints, seed or input fingerprints, and file counts and hashes.
The loader checks the catalogue, its monthly files and SET together.
A mismatched file or stale chain key stops the run.
Rebuild from source to migrate old `data/processed/` files.
Neither workflow reads them.
Each analysis stores its input manifest, penalty, scores, predictions and interval audit under `data/cache/<source>/<build>/<run>/`.
The licensed run also caches FRED, Shiller, SKEW and VIX there.
Earlier builds and runs remain on disk.

## Layout

```
implied_stock_distributions/
    config.py        paths, sample definition, every hyperparameter
    pricing.py       Black's formula on a forward, and its inversion
    forwards.py      forward and discount factor from put-call parity
    fitting.py       the shape-constrained call-price spline
    smoothing.py     the unconstrained implied-volatility baseline
    selection.py     cross-validated choice of the roughness penalty
    evaluation.py    CRPS, PIT, and the risk-neutral to physical tilt
    pipeline.py      one chain end to end: both fits, a benchmark, the scores
    benchmarks.py    reference forecasts to score against
    stats.py         Diebold-Mariano, block bootstrap, calibration tests
    validation.py    outputs checked against published external series
    synthetic.py     synthetic chains with a known true density
    demo.py          the whole pipeline on synthetic data
    datasets.py      source manifests, verified inputs and run caches
    data_access.py   cataloguing and loading processed chains
    plotting.py      the figures used in the notebook
notebooks/
    01_processing.ipynb   raw CSVs to monthly Parquet, plus settlement values
    02_project.ipynb      the analysis and the write-up
tests/                    pytest suite, checked against exact answers
docs/
    review-2026-11.md     the November 2026 review
```

## What is worth looking at

**The fit is a probability distribution by construction, and says so.**
The fitted call-price curve is a convex curve pinned at both ends: the boundary conditions `g(0) = 1`, `g'(0) = -1`, `g(x_max) = 0`, `g'(x_max) = 0` and `g'' >= 0` imply the interior slope and price bounds for one expiration.
For comparability with earlier fits we also impose zero density at both support endpoints.
This extra tail assumption affects full-support log skewness, especially with cheap puts far below the forward.
The solver checks raw constraints and finite pricing residuals before clipping numerical noise.
Grid mass and mean errors are reported separately.
The boundary conditions also imply two exact identities: the fitted density integrates to one, and its mean equals the forward implied by put–call parity.
Both are reported on every chain as correctness checks rather than imposed by renormalising afterwards.

**The baseline is a fair one.**
The implied-volatility baseline uses the same out-of-the-money quotes, the same support (volatility extrapolated flat beyond the traded strikes), and a smoothing bound set from each quote's estimated noise rather than a number chosen by eye.

**The free parameter is selected, not chosen.**
The roughness penalty is set by leave-out-every-fifth-strike cross-validation on out-of-sample pricing error, measured in half-spreads, and passed explicitly to every fit.
Selection uses quotes throughout the evaluation period and excludes realised outcomes.
The headline results are re-run at every penalty the cross-validation cannot tell apart.

**Forecast windows can overlap even at 30 days.**
The historical sample contains 170 distinct expiration labels.
Dependence can persist across them.
The paired score comparison uses an approximate row-based Newey–West lag and a bootstrap that resamples expiration months separately.
For calibration the selector keeps the monthly, two-month or three-month cadence where possible.
It compares the next quote time to the previous retained settlement and chooses the nearest eligible whole row within ten calendar days of target.
With daily data, the opening SET precedes the same day's closing quote.
Actual DTE uses settlement, including holiday adjustments and legacy Saturday labels.

The primary diagnostic is the 30-day constrained mean PIT. The other 26 comparisons are exploratory.
The uniform targets are 0.5 for the mean, 1 for the squared distance ratio `12 E[(U − 0.5)²]`, and 10% for the lowest-decile share.
Location shifts also affect squared distance.
None of the three identifies a particular premium.
Disjoint windows leave possible dependence through regimes, tuning and selection.
The tests assume independence and the t approximations can be unreliable on short panels.

**The outputs are checked against series the pipeline never sees.**
The short rate and dividend yield implied by the parity regression are compared with FRED and Shiller data, and the risk-neutral skewness with Cboe's SKEW index (not yet like-for-like; see section 3.1 of the [review](docs/review-2026-11.md)).

## Sample

`config.ANALYSIS_YEARS` is deliberately not contiguous.
Years whose vendor files carry too many indistinguishable duplicate option keys are excluded, and `config.EXCLUDED_YEARS` lists them; the coverage table at the end of `01_processing.ipynb` is the evidence.
Excluding 2020 removes the most informative regime in the sample for tail behaviour, and recovering it would be worth more than any modelling change.

Only standard monthly, AM-settled expirations are used, because those are the ones that settle against SET, the realised value everything is scored against.
The pricing clock uses a one-calendar-day adjustment for AM settlement.
Forecast intervals run through the settlement opening.

## Limitations

- The tails beyond the traded strike range are extrapolation governed by the roughness penalty, not by prices.
  The notebook reports how much mass lives there; a proper tail model (Figlewski-style GEV tails) would separate the smoothing question from the extrapolation question.
- Only static strike arbitrage is removed.
  Fengler's backward pass across maturities, which would make the three horizons mutually consistent, is not implemented.
- The CRRA parameter is estimated on the same observations used to measure the improvement, so the Part 3 result is an in-sample fit.
- Every forecast is scored against an index level.
  Nothing here is yet a trading signal; whether any of it is usable in live trading is a separate assessment that has not been done yet.
  The [review](docs/review-2026-11.md)'s open question on a time-series benchmark is the first step towards it.

## References

- Fengler, M. R. (2009). *Arbitrage-Free Smoothing of the Implied Volatility Surface.* Quantitative Finance 9(4), 417–428.
- Breeden, D. T. and Litzenberger, R. H. (1978). *Prices of State-Contingent Claims Implicit in Option Prices.* Journal of Business 51(4), 621–651.
- Gneiting, T. and Raftery, A. E. (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA 102(477), 359–378.
- Diebold, F. X. and Mariano, R. S. (1995). *Comparing Predictive Accuracy.* Journal of Business & Economic Statistics 13(3), 253–263.
- Bakshi, G., Kapadia, N. and Madan, D. (2003). *Stock Return Characteristics, Skew Laws, and the Differential Pricing of Individual Equity Options.* Review of Financial Studies 16(1), 101–143.
- Taylor, S. J. *Asset Price Dynamics, Volatility, and Prediction*, chapter 16.

## About

This project explores how option prices encode full probability distributions of future market outcomes, and how these distributions compare to realized returns.
This was originally a project that I completed as part of a quantitative finance course with The Erdős Institute, but has been significantly updated since then.
