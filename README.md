# UNG Rolling Forecast

Professional research system for daily low/close/high forecasts across the next five trading sessions.

## Principles

- Point-in-time data only; no look-ahead.
- Fail closed on stale, malformed, incomplete, or unconfirmed data.
- HistGradientBoosting is the only base learner. It is fit as a dense-history baseline and as
  point-in-time feature-group experts; new sparse feeds stay out of the baseline until they have
  enough real observations. Component forecasts and the final DMA forecast are recorded.
- Forecast vintages are immutable and scored only after their target session matures.
- Matured out-of-sample errors update horizon-specific Dynamic Model Averaging (DMA) weights.
  A multi-horizon adaptive conformal layer widens or tightens the DMA range from joint range misses.
- The system is research-only and does not execute trades.

## Development

```powershell
python -m pip install -e ".[dev]"
pytest
streamlit run streamlit_app.py
```

The dashboard itself loads without Alpaca credentials and can display saved forecasts. Alpaca
keys are needed only when refreshing market data. GitHub hosts this source repository; it does
not run the interactive Streamlit page. Launch it with the command above or deploy the repository
to a Streamlit-compatible host.

## Live data configuration

Set these environment variables in your local shell or deployment secret store; do not commit
credentials. For GitHub Actions, add `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` under the
repository's **Settings → Secrets and variables → Actions → New repository secret**.

For local Streamlit, copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and replace the placeholders. For Streamlit Community Cloud, paste
the same TOML entries into the app's **Settings → Secrets**. The app reads either Streamlit
secrets or the environment variables above.

- `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` are required for Alpaca US equity data. The
  collector requests consolidated SIP bars after the free feed's 15-minute access window.
- `ALPACA_OPTIONS_FEED` is optional (`indicative` by default; `opra` requires the relevant
  entitlement). The model summarizes the current UNG chain into volatility, skew, expected-move,
  and liquidity features.
- `EIA_API_KEY` enables official weekly working-gas storage API ingestion. If it is absent, the
  public EIA workbook is used. EIA Henry Hub daily spot history is also collected from its public
  workbook and lagged one UNG session because the workbook does not expose a release timestamp for
  each historical observation.
- `GLOOM_DATASETS_KEY` (or `GLOOM_API_KEY`) enables NYMEX Henry Hub futures-curve features.
- `UNGMJ_STORAGE_ROOT` can point to a persistent mounted volume. The ledger and compact raw-source
  archives are stored beneath that directory; without it, they use the repository's `data/` folder.
- CFTC positioning uses the official annual archive automatically; `CFTC_NATURAL_GAS_CSV_URL` can override it with an official normalized CSV export.
- Missing context sources leave the run `PROVISIONAL`; they never silently become zeroes.

The Streamlit dashboard is organized as a trading desk, forecast ladder, learning view, market
input monitor, and walk-forward simulation. The scheduled GitHub Actions runner stores the
forecast and outcome ledgers under `data/ledger/`.

The scheduled runner refits HistGradientBoosting experts from the latest available daily
history. It runs during the premarket collection windows on weekdays and commits the rolling
ledger plus a compact `data/public/forecast.json` snapshot. The Marthandan Hugging Face Static
Space reads that public snapshot; **Refresh latest** only reloads published results and does not
start a scan. Add `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` as GitHub Actions secrets to enable
the required Alpaca price feed. Add `EIA_API_KEY` and `GLOOM_DATASETS_KEY` as secrets to enable
those optional context feeds. Set `ALPACA_OPTIONS_FEED` as an Actions variable (`indicative` by
default; `opra` requires Alpaca entitlement). Do not put credentials in repository files.

The scheduled runner refits HistGradientBoosting experts from the latest available daily
history. Alpaca daily OHLCV (including VWAP/trade count when returned), two scheduled extended
session 1-minute summaries, delayed quote/trade snapshots, current options snapshots, and point-in-
time news features feed the model. Gloom contributes the current natural-gas futures curve. EIA
contributes weekly storage and lagged Henry Hub spot history; CFTC positioning remains an existing
supplemental feed. Current-only options, curve, quote, and news inputs are recorded as compact
timestamped feature vintages and become trainable only after enough real observations accumulate.
Raw EIA/CFTC history is content-addressed; raw news is retained in a bounded cache. API credentials
are never written into these records.

The runner refits HistGradientBoosting experts from the latest available daily
history. DMA uses only previously matured expert outcomes; the consensus is scored for
calibration and monitoring but excluded from the expert-weight calculation. Weights start
from an equal prior and adapt as evidence accumulates. This feedback loop does not guarantee
predictive accuracy.

Direction probability is kept unavailable until the model has enough matured out-of-sample
forecasts to fit its horizon-specific calibration. The former in-sample residual approximation
is no longer used. New forecast records also reference a compact, timestamped snapshot of the
aligned feature vector used at issue time. Alpaca daily bars are cached and incrementally updated
with split-adjusted prices to avoid downloading the full history on each persistent runner.

## Adaptive Trade Desk simulation

See [`TRADE_DESK_PLAN.md`](TRADE_DESK_PLAN.md) for the full architecture, data-source map,
alpha research loop, and staged build plan.

Run a future-blind walk-forward simulation of the 1–5 session path range forecasts:

```powershell
$env:PYTHONPATH = "src"
python simulate_trade_desk.py
```

The simulation compares momentum, trend, volatility/range, and volume experts, all using
HistGradientBoosting. It learns horizon-specific expert weights from matured forecast errors
and calibrates range widths from prior out-of-sample path misses. The Streamlit dashboard
provides an interactive simulation panel and download. With current feeds, these factors are
derived from UNG OHLCV only. Displayed factor
contributions are model associations and should not be interpreted as causal effects.
The report includes comparison with a zero-return close forecast and empirical range
coverage so that adaptive performance can be judged against simple baselines.

The dashboard's **Market input availability** table shows the latest UNG provider checks,
EIA storage and CFTC positioning observations, plus the latest EIA Henry Hub spot value.
Market depth and data providers without a configured, timestamped source remain labeled as
unavailable rather than treated as forecast features.

Alpaca supplies UNG daily SIP bars and one-minute extended-session bars. The scheduled
collector fetches after the 15-minute delay and records the premarket midpoint (6:45 a.m.
Eastern) and the one-hour-before-open snapshot (8:30 a.m. Eastern). Both are stored per
target session in `data/ledger/outside-rth-features.jsonl`. These are consolidated trade bars,
not bid/ask quotes or order-book depth. The outside-RTH expert learns from snapshots
collected forward and stays out of the forecast until it has at least 105 usable snapshots
for its own time slot (100 training rows after the horizon embargo). The walk-forward
simulation activates it after at least 100 saved snapshots.

## GitHub storage controls

The scheduled ledger keeps at most 365 days and 400 rows per model for forecasts/outcomes,
and the most recent 1,200 outside-RTH snapshots. It compacts JSONL rows, does not make duplicate
monthly archives, and stops a scheduled update if tracked JSON data exceeds an 8 MiB budget.
Large simulation output is available as a download and is not committed to the repository.

Click **Refresh data & forecast** to fetch configured feeds, score forecasts whose target sessions have
completed, refit the HistGradientBoosting experts, and refresh the forecast, scorecard, feed
inventory, and run report. Market depth and other unconfigured sources remain unavailable
until providers are added.

## Validation

```powershell
$env:PYTHONPATH = "src"
pytest -q
python run_forecast.py
```
