# Coastal Barrier Optimization

**Coastal flood-risk and protection screening**

A Streamlit decision-support application for water-level quality review,
extreme-value analysis, coastal risk screening, and preliminary seawall planning.

## Run the application

### Windows PowerShell

```bash
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 5000
```

If `python --version` says Python was not found, install a Python interpreter,
make sure it is added to `PATH`, and reopen PowerShell before continuing. The
`py` launcher is optional; these instructions use the `python` command.

The app opens at `http://localhost:5000`. Replit starts it with the configured
workflow. The app uses a light blue-and-white theme.

## Data format

Upload a water-level CSV with:

- A timestamp/date column
- A numeric water-level column
- A consistent vertical unit (m, cm, mm, or ft)

Water-level data is required to run an analysis. The app guesses the timestamp,
water-level, and optional quality-flag columns.
Confirm the selections in the sidebar and choose the unit used in the file.
NOAA sentinel values such as `-99999` are treated as missing.
Timezone offsets in timestamps are normalized to UTC. Timestamps without an
offset keep their written clock time; use a consistent time basis throughout
the input file.

Quality flags use `G` (good), `S` (storm event), `M` (missing), and `O`
(suspect/outlier). M observations are always excluded from statistics. G and S
are included; O is excluded by default and can be included from the sidebar.
Storm observations are highlighted on charts. If no quality column is present,
missing values are marked M and robustly unusual readings are marked O.
Unknown non-empty flags are treated as O.

An optional damage-curve CSV must contain `depth_above_wall_m` and
`damage_fraction` columns. The depth is excess water level above the protection
threshold: grade for the no-wall baseline and wall top with the barrier. The
damage fraction ranges from 0 to 1. The curve must start at `(0, 0)`
and its damage fraction cannot decrease as depth increases. Beyond the largest
supplied depth, the app holds the final fraction constant and reports the
probability in that extrapolated tail.

No water-level observations or damage curves are bundled with the app. Each
user supplies a water-level CSV. A damage curve is optional: upload a sourced
curve to calculate depth-based losses, or use the editable loss-fraction proxy.

## Analysis

- Reports G, S, M, and O counts and a 0–100 data-quality score.
- Flags unlabelled outliers using a robust median-absolute-deviation score and
  wide IQR fence. Without a source quality-flag column, auto-flagged O readings
  may include valid storm peaks and should be reviewed before fitting extremes.
  Source S observations retain their storm-event label and are included.
- Calculates descriptive statistics and calendar-year maxima. For regular
  hourly or daily records, years with less than 95% usable coverage or large
  gaps at a year boundary are identified and excluded from fitting by default.
  The coverage table also shows smaller gaps so users can review them.
- Fits Gumbel and generalized extreme value (GEV) distributions to annual
  maxima using maximum likelihood; compares AIC, BIC, and quantile RMSE, with
  automatic model selection by lowest AIC.
- Reports 10-, 25-, 50-, and 100-year return levels and interactive
  Plotly charts.
- Estimates wall-top elevation as annual maximum water level + sea-level rise + freeboard.
  Recommended height above grade is the positive difference between that value
  and the entered coast elevation.
- Estimates annual overtopping probability, expected losses with and without a
  barrier, discounted avoided losses, net present value, and a constant-risk
  screening benefit–cost ratio. Future climate scenarios do not change that
  lifecycle calculation.
- Optionally accepts a site-specific damage-curve CSV and integrates expected
  loss over annual-maximum quantiles; without a curve, it uses the user-entered
  loss-fraction proxy.
- Accepts editable low, medium, and high local sea-level-rise inputs for 2030,
  2050, and 2100, and tests wall heights from 3–15 m in 0.1 m steps.
- Exports a QA/QC summary CSV, cleaned-data CSV, and downloadable PDF report.
- Uses sidebar navigation, cached CSV cleaning/model fitting, sampled charts,
  and bounded table previews to keep large uploads responsive. Full input rows
  remain in calculations and downloads.

## Important limitations

This tool provides planning-level recommendations and does not replace detailed
engineering design performed by licensed coastal engineers. The annual-maxima
approach assumes a stationary series and comparable annual observations.
Return levels beyond the observed record are extrapolations and can be highly
uncertain for short records. The app marks finite-endpoint cases model-limited
and withholds unsupported exceedance and economic values. Verify datum, units,
quality flags, local design standards, wave run-up, overtopping, geotechnical conditions, construction
details, maintenance, lifecycle cost, and discounting before making decisions.

The screening cost is wall length × wall height × entered cost per square metre
of wall face; it scales linearly and omits foundations, maintenance, and other
site-specific costs. The lifecycle benefit–cost ratio discounts estimated
avoided annual flood losses over the editable project life and discount rate.
It omits changing annual risk, maintenance, residual value, and other lifecycle
effects. If a damage curve is uploaded, it must start at
`(0, 0)`, use nondecreasing damage fractions from 0 to 1, and represent
water-level excess above the protection threshold. The app holds the last
fraction constant above the curve's maximum depth; the curve does not model
flood hydraulics or damage timing. Without a curve, expected annual loss is a
transparent user-entered loss-fraction proxy. The constant-risk screening BCR
compares the discounted present value of estimated avoided loss with initial
cost; it is not a full lifecycle appraisal.
Risk categories are screening bands, not regulatory standards. Climate scenario
values must come from local projections; the app does not invent regional
forecasts.

## Tests

Run the focused unit tests with:

```bash
python -m unittest discover -s tests -v
```

## Project structure

```text
app.py
modules/
  dashboard.py
  data_processing.py
  economics.py
  extreme_value.py
  streamlit_app.py
  visualizations.py
reports/
  pdf_report.py
tests/
requirements.txt
README.md
.streamlit/config.toml
```
