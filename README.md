# ClimX — Climate Emulation and Extreme Climate Index Prediction

## Project Overview

This project develops a climate emulation pipeline for the ClimX Main Track competition using the NorESM2-MM climate model dataset.

The objective is to reconstruct future climate behavior under the **SSP2-4.5 (SSP245)** scenario using historical climate observations, alternative future scenario trajectories, and known external climate forcings.

The project combines:

- Climate data engineering and schema validation.
- Exploratory climate analysis across five EDA phases.
- Leakage-aware feature engineering.
- Scenario-transfer validation.
- Classical machine learning benchmarks.
- Deep learning with spatial convolutional neural networks.
- ExtraTrees–CNN ensemble modeling.
- Mathematical derivation of annual climate extreme indices.
- Spatial reconstruction and submission generation.

The workflow prioritizes reproducibility, physically meaningful climate diagnostics, scenario generalization, and computational efficiency.

---

# 1. Dataset and Competition Context

## 1.1 Data source

The competition provides NorESM2-MM daily climate data with external forcing information.

The supplied archive contains:

| Dataset | Coverage | Purpose |
|---|---|---|
| Historical 1 | 1850–1931 | Historical climate training |
| Historical 2 | 1932–2014 | Historical climate training |
| SSP126 | 2015–2100 | Alternative scenario training |
| SSP370 | 2015–2100 | Alternative scenario training |
| SSP585 | 2015–2100 | Alternative scenario training |
| SSP245 forcings | 2015–2100 | Test predictors |

The competition's supplied Lite dataset uses a 12 × 18 spatial grid, corresponding to a 16× spatially subsampled representation.

### Historical NetCDF files

- `NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_hist_train_1850_1931.nc`
- `NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_hist_train_1932_2014.nc`

### Future scenario files

- `NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_ssp126.nc`
- `NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_ssp370.nc`
- `NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_ssp585.nc`
- `NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_test_forcings_ssp245.nc`

## 1.2 Dataset dimensions

The historical files have the following dimensions:

| Dimension | Size |
|---|---:|
| Latitude | 12 |
| Longitude | 18 |
| Spatial cells | 216 |
| Historical time, first file | 29,930 days |
| Historical time, second file | 30,294 days |

The SSP245 test forcing dataset contains:

| Dimension | Size |
|---|---:|
| Latitude | 12 |
| Longitude | 18 |
| Spatial cells | 216 |
| Daily time steps | 31,389 |
| Monthly forcing steps | 1,032 |
| Annual forcing steps | 86 |

The test period covers January 1, 2015 through December 30, 2100, using a no-leap calendar.

The final day of 2100 is absent from the supplied daily test sequence.

## 1.3 Climate variables

Seven daily climate variables were used in model development.

| Variable | Description | Original units |
|---|---|---|
| `tas` | Near-surface mean temperature | K |
| `tasmax` | Daily maximum temperature | K |
| `tasmin` | Daily minimum temperature | K |
| `pr` | Precipitation flux | kg m⁻² s⁻¹ |
| `huss` | Near-surface specific humidity | kg/kg |
| `psl` | Sea-level pressure | Pa |
| `sfcWind` | Near-surface wind speed | m/s |

## 1.4 External forcing variables

Ten forcing variables were incorporated:

| Variable | Description |
|---|---|
| `BC_AX` | Black carbon aerosol forcing |
| `BC_N` | Black carbon concentration/forcing component |
| `OM_NI` | Organic matter aerosol component |
| `SO2` | Sulfur dioxide emissions/forcing |
| `SO4_PR` | Sulfate aerosol component |
| `CF2CL2_LBC` | Halocarbon forcing |
| `CFC11eq_LBC` | CFC-11-equivalent forcing |
| `CH4_LBC` | Methane forcing |
| `CO2_LBC` | Carbon dioxide forcing |
| `N2O_LBC` | Nitrous oxide forcing |

The forcing data have different temporal resolutions. The feature pipeline aligns monthly and annual forcing information with daily climate records.

---

# 2. Data Engineering

## 2.1 NetCDF ingestion

The source files are NetCDF datasets. Xarray was used for climate-data ingestion and dimensional inspection.

The dataset uses a `noleap` calendar. Standard pandas datetime decoding is not appropriate for all dates in these files.

The workflow therefore uses:

```python
xr.coders.CFDatetimeCoder(use_cftime=True)
```

This preserves the climate-model calendar semantics and avoids out-of-bounds datetime errors.

Calendar information was extracted from `cftime` objects where necessary rather than relying on unsupported datetime operations.

## 2.2 Unit normalization

Climate variables were converted into consistent physical units.

| Variable | Conversion |
|---|---|
| `tas` | K → °C |
| `tasmax` | K → °C |
| `tasmin` | K → °C |
| `pr` | kg m⁻² s⁻¹ → mm/day, multiplied by 86,400 |
| `psl` | Pa → hPa |
| `huss` | Retained |
| `sfcWind` | Retained in m/s |

Temperature conversions were performed using:

\[
T_{^\circ C}=T_K-273.15
\]

Precipitation conversion:

\[
P_{\text{mm/day}}=P_{\text{kg m}^{-2}\text{s}^{-1}}\times86400
\]

Pressure conversion:

\[
PSL_{\text{hPa}}=\frac{PSL_{\text{Pa}}}{100}
\]

## 2.3 DuckDB-based data engineering

DuckDB was selected for analytical querying and efficient Parquet processing.

The data engineering workflow included:

1. Inspecting the original NetCDF schemas.
2. Validating dimensions, coordinates, and variables.
3. Aligning daily climate data with monthly and annual forcings.
4. Validating scenario identifiers and temporal coverage.
5. Converting processed records into Parquet.
6. Building model-ready training and test datasets.
7. Performing SQL-based integrity checks.

The processed workspace was organized around:

```text
/kaggle/working/climx/
├── parquet/
│   ├── daily_climate/
│   ├── monthly_forcings/
│   └── annual_forcings/
├── features/
│   ├── train/
│   └── test_ssp245/
├── mlflow/
└── submission_work/
```

## 2.4 Parquet export statistics

The processed Parquet collection contained:

| Dataset | Files | Rows |
|---|---:|---:|
| Daily climate | 423 | 33,348,456 |
| Monthly forcings | 509 | 1,319,328 |
| Annual forcings | 5 | 509 |
| **Total** | **937** | **34,668,293** |

The counts above refer to the individual exported collections, not a deduplicated count of unique climate dates.

## 2.5 Feature-table validation

The resulting training and test feature tables were checked for:

- Missing target variables.
- Missing forcing values.
- Duplicate temporal-spatial keys.
- Inconsistent scenario labels.
- Incomplete joins.
- Spatial-grid consistency.
- Temporal coverage.

Historical daily files used separate labels:

- `historical_1850_1931`
- `historical_1932_2014`

These were mapped to the common forcing scenario label `historical` during the join.

The resulting joins had complete monthly and annual forcing coverage for the audited training records.

The SSP245 test feature dataset contained:

- 6,780,024 daily spatial records.
- 31,389 daily dates.
- 216 grid cells per date.
- No missing monthly forcing records.
- No missing annual forcing records.

The expected record count was verified:

\[
31,389\times216=6,780,024
\]

---

# 3. Exploratory Data Analysis

Five EDA phases were completed.

The EDA archive was organized into:

```text
climx_eda_phase1/
climx_eda_phase2/
climx_eda_phase3/
climx_eda_phase4/
climx_eda_phase4_1/
```

The consolidated archive was prepared at:

```text
/kaggle/working/climx_eda_archive.zip
```

## 3.1 Phase 1 — Data integrity and univariate climate analysis

The first phase focused on understanding the raw climate variables and identifying data-quality issues.

Analyses included:

- Dataset integrity and schema checks.
- Missing-value analysis.
- Physical-unit verification.
- Distributional analysis.
- Monthly climatologies.
- Seasonal variation.
- Long-term trends.
- Extreme quantiles.
- Temporal autocorrelation.
- Distributional summaries.

Quantiles were examined at:

\[
[0.001,0.01,0.05,0.25,0.50,0.75,0.95,0.99,0.999]
\]

This provided an initial characterization of climate variability and tail behavior.

## 3.2 Phase 2 — Spatial climatology and heterogeneity

The second phase investigated spatial differences across the 216 grid cells.

Analyses included:

- Spatial climatological means.
- Spatial variability.
- Grid-cell quantiles.
- Monthly and seasonal spatial patterns.
- Spatial temperature ranges.
- Diurnal temperature range.
- Spatial trends.
- Heterogeneity across grid cells.

One important result was the strong spatial variation in climatological temperature.

Example historical temperature summary:

| Statistic | Result |
|---|---:|
| Mean of grid-cell means | 4.44243 °C |
| Standard deviation of grid-cell means | 20.0203 °C |
| Mean temporal standard deviation | 5.76882 °C |
| Mean grid-cell 99th percentile | 13.93659 °C |
| Mean trend | +0.02713 °C/decade |
| Minimum grid-cell trend | −0.03960 °C/decade |
| Maximum grid-cell trend | +0.10550 °C/decade |

The spatial results motivated retaining latitude, longitude, and area weighting as model inputs and evaluation considerations.

## 3.3 Phase 3 — Anomalies, dependence, and extreme events

The third phase investigated relationships between climate variables and the temporal and spatial structure of extremes.

Analyses included:

- Calendar-month climatologies.
- Climate anomalies.
- Raw and anomaly correlation matrices.
- Sampled Spearman correlations.
- Lagged cross-variable correlations.
- Adjacent-grid temporal dependence.
- Local monthly thresholds.
- Compound extremes.
- Extreme-event persistence.
- Consecutive-day spells.

Lagged relationships investigated included:

- `tasmax` → `pr`
- `tasmax` → `huss`
- `tasmax` → `sfcWind`
- `tas` → `psl`
- `pr` → `huss`
- `tasmin` → `tasmax`

The lag search covered positive and negative lags up to 30 days.

The phase established that climate variables cannot be treated as independent, spatially isolated daily observations.

## 3.4 Phase 4 — Stochastic climate diagnostics

The fourth phase investigated global climate dynamics using cosine-latitude-weighted spatial aggregation.

The historical period covered 1850–2013:

\[
164\times365=59,860\text{ days}
\]

The area-weighted global mean for variable \(X\) was calculated as:

\[
\bar X_t=
\frac{\sum_i \cos(\phi_i)X_{i,t}}
{\sum_i \cos(\phi_i)}
\]

where \(\phi_i\) represents grid-cell latitude.

Analyses included:

- Area-weighted global climate time series.
- Calendar-month anomaly construction.
- Linear detrending sensitivity.
- Kramers–Moyal drift and diffusion diagnostics.
- Conditional mutual information.
- Temporal autocorrelation.
- Variance scaling.

### Selected findings

Daily temperature increments exhibited substantial heavy-tailed behavior.

Approximate excess kurtosis:

| Variable | Excess kurtosis |
|---|---:|
| `tas` | 37.39 |
| `tasmax` | 32.82 |
| `tasmin` | 33.35 |
| `pr` | 0.13 |
| `huss` | 20.35 |
| `psl` | 0.78 |
| `sfcWind` | 0.04 |

The conditional mutual information diagnostics indicated measurable dependence, with selected estimates including:

| Variable | Conditional mutual information |
|---|---:|
| `sfcWind` | 0.0789 |
| `psl` | 0.0345 |

These results suggested that simple independent-noise assumptions would be insufficient to represent all climate dynamics.

## 3.5 Phase 4.1 — Higher-order stochastic diagnostics

The final EDA phase extended the stochastic analysis.

Investigations included:

- Higher-order Kramers–Moyal diagnostics.
- Markov-property sensitivity.
- Conditional volatility.
- Squared-increment autocorrelation.
- Temporal scaling behavior.
- Nonlinear dependence.

### Findings and interpretation

The diagnostics did not establish a simple Brownian or state-independent diffusion model.

Temperature showed mean-reverting behavior and heavy-tailed increments.

Variance-scaling regressions had approximately:

| Diagnostic | Median \(R^2\) |
|---|---:|
| Monthly scaling | 0.161 |
| Detrended scaling | 0.144 |

No statistically significant slopes were detected in the reported diffusion-scaling regressions.

These results were treated as exploratory diagnostics rather than proof of a particular stochastic differential equation.

### EDA conclusion

The EDA work established the following modeling considerations:

1. Climate distributions are spatially heterogeneous.
2. Temporal and cross-variable dependence matters.
3. Extreme events and heavy-tailed behavior require attention.
4. Climate dynamics cannot be reduced to simple independent Brownian noise.
5. Scenario forcing and spatial context should be retained in the model.
6. Validation must reflect scenario transfer rather than random row sampling.

The project then moved into feature engineering and model development.

---

# 4. Feature Engineering

## 4.1 Feature design

The feature pipeline was designed to represent temporal position, spatial location, and external climate forcing.

The final 22-feature model input was:

```python
FEATURES = [
    "year_from_1850",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",

    "lat",
    "lon",
    "lat_sin",
    "lat_cos",
    "lon_sin",
    "lon_cos",
    "area_weight",

    "BC_AX",
    "BC_N",
    "OM_NI",
    "SO2",
    "SO4_PR",

    "CF2CL2_LBC",
    "CFC11eq_LBC",
    "CH4_LBC",
    "CO2_LBC",
    "N2O_LBC"
]
```

The target variables were:

```python
TARGETS = [
    "tas",
    "tasmax",
    "tasmin",
    "pr",
    "huss",
    "psl",
    "sfcWind"
]
```

## 4.2 Calendar features

Cyclical calendar features were created using sine and cosine transformations.

For month:

\[
month_{sin}=\sin\left(\frac{2\pi m}{12}\right)
\]

\[
month_{cos}=\cos\left(\frac{2\pi m}{12}\right)
\]

Equivalent cyclic representations were used for day-of-year.

This avoids treating the transition between December and January as a large numerical discontinuity.

## 4.3 Spatial features

Spatial inputs included:

- Latitude.
- Longitude.
- Sine and cosine transformations of coordinates.
- Cosine-latitude area weights.

These allow models to distinguish geographical regimes and represent the nonuniform area represented by latitude-longitude grid cells.

## 4.4 Forcing features

External forcing variables were joined to the daily climate records using their appropriate temporal keys.

No future SSP245 target climate observations were used as predictors.

The SSP245 test dataset contains forcings rather than daily climate targets.

---

# 5. Validation Strategy

Random row splitting was avoided because adjacent dates and neighboring grid cells are strongly dependent.

The primary transfer experiment used:

**Training scenarios**
- Historical
- SSP126
- SSP585

**Validation scenario**
- SSP370

This tested whether models trained on other climate pathways could generalize to an unseen pathway.

The validation was performed using a deterministic 1% row sample for the classical machine learning pilot.

The CNN used a separate complete-date sample, retaining all 216 spatial cells for every selected date.

This preserved spatial structure for convolutional learning.

The CNN validation contained:

- 312 SSP370 snapshots.
- 12 latitude rows.
- 18 longitude columns.
- 216 spatial cells per snapshot.

The resulting validation tensors had dimensions:

```text
X_valid: (312, 12, 18, 22)
Y_valid: (312, 12, 18, 7)
```

The scenario-transfer experiment is useful but does not replace additional temporal extrapolation and multi-scenario validation.

---

# 6. Classical Machine Learning Benchmarks

The initial benchmark included:

- LightGBM
- CatBoost
- ExtraTrees

Separate models were trained for each target variable.

Precipitation was transformed using:

\[
P'=\log(1+\max(P,0))
\]

Predictions were transformed back using:

\[
\hat P=\exp(\hat P')-1
\]

ExtraTrees used median imputation and the following primary configuration:

```python
ExtraTreesRegressor(
    n_estimators=150,
    max_features=1.0,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42
)
```

## 6.1 Pilot results

The following scores are from the 1% row-sampled SSP370 validation experiment.

| Target | LightGBM NSE | CatBoost NSE | ExtraTrees NSE |
|---|---:|---:|---:|
| tas | 0.98179 | 0.98441 | **0.98488** |
| tasmax | 0.98037 | 0.98315 | **0.98360** |
| tasmin | 0.98286 | 0.98545 | **0.98576** |
| huss | 0.97412 | 0.97737 | **0.97835** |
| pr | 0.42048 | 0.42603 | **0.43034** |
| psl | 0.67782 | **0.67865** | 0.67590 |
| sfcWind | 0.67111 | 0.67566 | **0.67567** |

ExtraTrees performed best or tied for best in most targets.

CatBoost achieved the highest NSE for pressure.

### 6.2 Comparison against climatology

The monthly grid-cell climatology baseline was also evaluated.

| Target | Baseline NSE |
|---|---:|
| tas | 0.97619 |
| tasmax | 0.97545 |
| tasmin | 0.97678 |
| huss | 0.96502 |
| pr | 0.45906 |
| psl | 0.67717 |
| sfcWind | 0.67755 |

An important result was that the precipitation baseline outperformed all three tree models in this pilot.

This demonstrated that high performance on temperature does not automatically translate to accurate precipitation reconstruction.

### 6.3 ExtraTrees RMSE

| Target | ExtraTrees RMSE |
|---|---:|
| tas | 2.57780 |
| tasmax | 2.67471 |
| tasmin | 2.52838 |
| huss | 0.00096 |
| pr | 2.20191 |
| psl | 7.83090 |
| sfcWind | 1.44527 |

---

# 7. Deep Learning — Spatial CNN

## 7.1 Residual CNN

A spatial residual CNN was developed using complete 12 × 18 climate-grid snapshots.

The architecture used:

- Convolutional feature extraction.
- Residual blocks.
- Layer normalization.
- PReLU activations.
- Dilated convolutions.
- A multi-target output layer.

The model was trained with normalized climate inputs and normalized target variables.

Precipitation used the log-transformed target representation.

Early stopping and best-model checkpointing were used.

## 7.2 Residual CNN results

| Target | RMSE | MAE | Bias | NSE |
|---|---:|---:|---:|---:|
| tas | 2.730407 | 1.833811 | 0.227264 | 0.982912 |
| tasmax | 2.878830 | 1.945828 | 0.202153 | 0.980848 |
| tasmin | 2.702825 | 1.847355 | 0.241697 | 0.983632 |
| pr | 2.224234 | 1.299043 | -0.392712 | 0.434720 |
| huss | 0.001015 | 0.000727 | 0.000026 | 0.975692 |
| psl | 7.636483 | 5.253438 | -0.013677 | 0.692332 |
| sfcWind | 1.439368 | 1.091034 | 0.012377 | 0.676953 |

The CNN was competitive with the tree models and showed particular value for spatially dependent targets.

## 7.3 MultiScale CNN

A second CNN architecture was developed to examine multi-scale spatial representations.

It incorporated parallel feature branches:

- 1 × 1 convolutions.
- 3 × 3 convolutions.
- Dilated 3 × 3 convolutions.
- Average pooling.
- Max pooling.
- Feature concatenation.
- Residual blocks.

The model used 64/96-channel feature representations and was trained with early stopping.

### MultiScale CNN results

| Target | RMSE | MAE | Bias | NSE |
|---|---:|---:|---:|---:|
| tas | 2.773546 | 1.888959 | -0.239566 | 0.982368 |
| tasmax | 2.882087 | 1.959085 | -0.156851 | 0.980805 |
| tasmin | 2.710099 | 1.847460 | 0.055647 | 0.983544 |
| pr | 2.233399 | 1.300467 | -0.421120 | 0.430053 |
| huss | 0.001014 | 0.000717 | -0.000024 | 0.975731 |
| psl | 7.625311 | 5.272768 | -0.014281 | 0.693231 |
| sfcWind | 1.443251 | 1.094769 | -0.014264 | 0.675208 |

The MultiScale CNN did not provide a consistent improvement over the original residual CNN.

Its small improvements in humidity and pressure were offset by small losses in other targets.

---

# 8. ExtraTrees–CNN Hybrid Ensemble

## 8.1 Motivation

The classical ExtraTrees models and spatial CNNs exhibited complementary strengths.

Rather than selecting one model for every variable, an ensemble was constructed.

The ExtraTrees models were retrained using the same complete-date spatial samples used by the CNN, ensuring that both sets of predictions were aligned on the same validation snapshots.

This alignment was essential for valid residual correlation and blending experiments.

The aligned validation arrays had dimensions:

```text
(312, 12, 18, 7)
```

## 8.2 Aligned model comparison

| Target | ExtraTrees NSE | MultiScale CNN NSE |
|---|---:|---:|
| tas | 0.982875 | 0.982368 |
| tasmax | 0.981485 | 0.980805 |
| tasmin | 0.984021 | 0.983544 |
| pr | 0.408891 | 0.430053 |
| huss | 0.976686 | 0.975731 |
| psl | 0.642516 | 0.693231 |
| sfcWind | 0.642813 | 0.675208 |

ExtraTrees performed better for the three temperature targets and humidity.

The CNN performed better for precipitation, pressure, and wind.

This motivated a target-specific ensemble.

## 8.3 Blending methodology

The blended prediction was calculated as:

\[
\hat y_{blend}=
\alpha\hat y_{ET}+
(1-\alpha)\hat y_{CNN}
\]

The ExtraTrees coefficient was optimized separately for each target on the SSP370 validation set.

The resulting weights were:

```python
BEST_ALPHAS = {
    "tas": 0.55,
    "tasmax": 0.56,
    "tasmin": 0.55,
    "pr": 0.30,
    "huss": 0.57,
    "psl": 0.05,
    "sfcWind": 0.15
}
```

The complementary weight belongs to the CNN.

## 8.4 Residual correlation

| Target | Residual correlation |
|---|---:|
| tas | 0.847781 |
| tasmax | 0.838809 |
| tasmin | 0.848660 |
| pr | 0.954937 |
| huss | 0.858275 |
| psl | 0.917310 |
| sfcWind | 0.933399 |

Although residuals were positively correlated, blending still produced improvements across all seven targets.

The largest gains occurred in the temperature targets.

## 8.5 Optimized blend results

| Target | RMSE | MAE | Bias | NSE | Variance ratio |
|---|---:|---:|---:|---:|---:|
| tas | 2.643350 | 1.700014 | -0.106967 | 0.983985 | 0.993141 |
| tasmax | 2.735963 | 1.756146 | -0.052169 | 0.982702 | 0.993536 |
| tasmin | 2.585260 | 1.675098 | 0.010658 | 0.985025 | 0.990169 |
| pr | 2.224308 | 1.301822 | -0.392313 | 0.434683 | 0.598834 |
| huss | 0.000967 | 0.000677 | -0.000005 | 0.977936 | 0.988180 |
| psl | 7.623302 | 5.266178 | -0.021146 | 0.693393 | 0.836237 |
| sfcWind | 1.440892 | 1.091686 | -0.007554 | 0.676269 | 0.813466 |

### Interpretation

The optimized ensemble improved on the best individual model for every target in the aligned validation experiment.

The most substantial improvements were:

- Mean temperature.
- Maximum temperature.
- Minimum temperature.

Precipitation, pressure, and wind improvements were comparatively marginal.

The precipitation variance ratio of approximately 0.60 remains a major limitation. It indicates substantial underestimation of daily variability.

**Validation caveat:** the blend coefficients were optimized and evaluated on the same SSP370 validation scenario. These results are exploratory and likely optimistic. Independent scenario validation is needed for an unbiased generalization estimate.

---

# 9. MLflow Experiment Tracking

MLflow was configured with SQLite-backed tracking rather than the deprecated filesystem-only tracking approach.

The experiment name was:

```text
ClimX_Climate_Emulation
```

The tracking database was configured under:

```text
/kaggle/working/climx/mlflow/mlflow.db
```

The intended tracking structure includes:

- Model name.
- Target variable.
- Validation scenario.
- RMSE.
- MAE.
- Bias.
- NSE.
- R².
- Weighted NSE.
- Model artifacts.

The experiment infrastructure was tested, but the initial setup test run should not be treated as a completed model benchmark.

The benchmark results documented above are the actual reported evaluation results, independent of whether every run was successfully registered in MLflow.

---

# 10. Submission Target Analysis

The competition sample submission contains 4,755,456 rows and 16 columns.

The schema is:

| Column | Data type |
|---|---|
| `row_id` | BIGINT |
| `TXx` | DOUBLE |
| `TNn` | DOUBLE |
| `SU` | BIGINT |
| `TR` | BIGINT |
| `FD` | BIGINT |
| `ID` | BIGINT |
| `WSDI` | BIGINT |
| `CSDI` | BIGINT |
| `GSL` | BIGINT |
| `Rx5day` | DOUBLE |
| `CDD` | BIGINT |
| `CWD` | BIGINT |
| `R95p` | DOUBLE |
| `R10mm` | BIGINT |
| `SDII` | DOUBLE |

The row count factors exactly as:

\[
4,755,456=86\times192\times288
\]

This strongly suggests 86 annual fields over a 192 × 288 grid.

The sample's first and last row IDs are 0 and 4,755,455.

The observed sample row patterns are consistent with annual spatial fields, but the exact row-to-coordinate mapping still requires confirmation.

## 10.1 Important target mismatch

The daily climate models predict:

```text
tas
tasmax
tasmin
pr
huss
psl
sfcWind
```

The sample submission instead requires 15 annual climate indices.

Therefore, the daily model predictions must be transformed into annual indices.

This is not a direct regression problem with seven outputs renamed as 15 outputs.

---

# 11. Mathematical Climate Index Construction

The planned index-generation approach follows conventional climate-extreme index definitions associated with the ETCCDI framework.

Let:

- \(TX_t\): daily maximum temperature.
- \(TN_t\): daily minimum temperature.
- \(P_t\): daily precipitation.

The index definitions are summarized below.

| Index | Definition |
|---|---|
| TXx | Annual maximum of daily maximum temperature |
| TNn | Annual minimum of daily minimum temperature |
| SU | Number of days with TX > 25°C |
| TR | Number of days with TN > 20°C |
| FD | Number of days with TN < 0°C |
| ID | Number of days with TX < 0°C |
| WSDI | Days belonging to warm spells of at least six consecutive days above the calendar-day 90th percentile |
| CSDI | Days belonging to cold spells of at least six consecutive days below the calendar-day 10th percentile |
| GSL | Growing-season length based on sustained 5°C temperature crossings |
| Rx5day | Maximum five-day precipitation accumulation |
| CDD | Maximum consecutive dry days, with precipitation < 1 mm |
| CWD | Maximum consecutive wet days, with precipitation ≥ 1 mm |
| R95p | Precipitation accumulated on days exceeding the reference wet-day 95th percentile |
| R10mm | Number of days with precipitation ≥ 10 mm |
| SDII | Mean precipitation on wet days |

## 11.1 Reference-period thresholds

The initial implementation uses 1961–1990 as the reference period for percentile-based indices.

Calendar-day thresholds are calculated using a five-day moving window.

For warm spells:

\[
TX_t>TX_{90,t}
\]

For cold spells:

\[
TN_t<TN_{10,t}
\]

The six-day spell requirement is then applied to consecutive qualifying days.

These reference-period and threshold conventions must match the competition's actual target-generation methodology to be considered fully compliant.

## 11.2 Precipitation indices

Five-day precipitation accumulation:

\[
Rx5day=\max_t\left(\sum_{k=0}^{4}P_{t-k}\right)
\]

Consecutive dry days:

\[
CDD=\max(\text{consecutive runs where }P_t<1)
\]

Consecutive wet days:

\[
CWD=\max(\text{consecutive runs where }P_t\geq1)
\]

Simple daily intensity index:

\[
SDII=
\frac{\sum_t P_tI(P_t\geq1)}
{\sum_t I(P_t\geq1)}
\]

Very wet day precipitation:

\[
R95p=\sum_t P_tI(P_t>P_{95})
\]

## 11.3 Temperature units

The daily climate models operate in Celsius after conversion.

The sample submission's TXx and TNn values are in a range consistent with Kelvin.

Therefore, temperature extrema are converted back:

\[
TXx_K=TXx_C+273.15
\]

\[
TNn_K=TNn_C+273.15
\]

Threshold-day calculations remain in Celsius.

---

# 12. SSP245 Daily Prediction Pipeline

The SSP245 test data contains forcings but no daily climate targets.

The trained ExtraTrees–CNN ensemble is used to generate daily predictions.

The daily inference pipeline uses:

1. The 22 engineered features.
2. The saved CNN feature mean and standard deviation.
3. The trained MultiScale CNN.
4. The fitted ExtraTrees models.
5. The target-specific ensemble weights.

The CNN input transformation is:

\[
X_{scaled}=
\frac{X-\mu_X}{\sigma_X}
\]

The CNN output is restored using:

\[
\hat Y=\hat Y_{scaled}\sigma_Y+\mu_Y
\]

Precipitation predictions are transformed back from log space.

ExtraTrees predictions are calculated using raw feature values, matching the original tree-model training pipeline.

The ensemble is applied separately to:

- `tasmax`
- `tasmin`
- `pr`

These are the primary inputs required for the annual extreme climate indices.

## 12.1 Daily prediction output

The completed daily prediction array had shape:

```text
(31389, 12, 18, 3)
```

The prediction variables are ordered as:

```text
tasmax
tasmin
pr
```

Observed prediction ranges:

| Variable | Minimum | Maximum |
|---|---:|---:|
| tasmax | -57.903786 °C | 40.677406 °C |
| tasmin | -60.668156 °C | 31.034153 °C |
| pr | -0.033965 mm/day | 13.629166 mm/day |

The initial output contained no NaNs or infinite values.

The small negative precipitation predictions were identified and scheduled for nonnegative clipping.

The temperature outputs were checked for physical ordering.

---

# 13. Spatial Reconstruction

The model operates on a 12 × 18 grid, whereas the sample submission appears to require 192 × 288 spatial fields.

The proposed spatial reconstruction procedure is:

1. Calculate annual indices on the coarse grid.
2. Construct the target latitude and longitude coordinates.
3. Interpolate each annual index field to the full grid.
4. Preserve periodicity across the longitude boundary.
5. Flatten annual fields into submission row order.

The interpolation implementation uses `RegularGridInterpolator` with linear interpolation and periodic longitude extension.

This is a pragmatic spatial reconstruction strategy, not true dynamical downscaling.

It cannot recover unresolved fine-scale precipitation extremes, local temperature variability, or subgrid topographic effects.

The full-resolution grid coordinate assumptions and the exact `row_id` mapping require independent verification before submission.

---

# 14. Submission Validation Requirements

Before considering the submission final, the following checks must pass:

- Exactly 4,755,456 rows.
- Exactly 16 columns.
- Correct column names and ordering.
- Unique row IDs.
- Row IDs covering 0–4,755,455.
- No missing values.
- No infinite values.
- Correct output data types.
- Integer-valued count indices.
- Physically plausible temperature and precipitation statistics.
- Correct annual grouping.
- Correct latitude/longitude ordering.
- Correct handling of the incomplete final day in 2100.
- Successful Parquet write and read-back.

The intended output location is:

```text
/kaggle/working/climx/submission_ssp245.parquet
```

A successful Parquet write alone is not proof of a correct competition submission. The spatial mapping and index conventions must also be verified.

---

# 15. Limitations and Outstanding Work

Several limitations must be documented.

## 15.1 Scenario validation

The primary transfer validation used SSP370 as a held-out scenario.

The ensemble coefficients were optimized on the same validation scenario used to report final blend metrics.

An independent validation scenario is necessary to obtain an unbiased estimate.

## 15.2 Precipitation variance shrinkage

The optimized blend's precipitation variance ratio was approximately:

\[
0.598834
\]

This indicates substantial underestimation of precipitation variability.

It is particularly relevant to:

- Rx5day.
- CDD.
- CWD.
- R95p.
- R10mm.
- SDII.

These indices may be systematically biased when derived from smoothed daily predictions.

## 15.3 Full-resolution reconstruction

The available model data are spatially subsampled.

Interpolation cannot reconstruct unresolved fine-scale variability.

The 192 × 288 submission grid therefore requires careful spatial mapping and should not be interpreted as a true 192 × 288 daily climate simulation.

## 15.4 Incomplete terminal day

The SSP245 sequence ends on December 30, 2100.

The final no-leap day is absent.

Repeating December 30 as a substitute is only a provisional approximation and may affect annual extrema and spell-based indices.

## 15.5 Index-definition compatibility

The competition's exact target-generation conventions have not yet been independently established.

Potential differences include:

- Reference-period selection.
- Percentile bootstrap.
- Calendar-day threshold windows.
- Spell-boundary treatment.
- Growing-season calculation.
- Precipitation threshold definitions.
- Missing-day handling.
- Spatial row mapping.

These details can materially change the derived indices.

---

# 16. Reproducibility and Workspace Structure

The primary project workspace is:

```text
/kaggle/working/
│
├── climx/
│   ├── parquet/
│   │   ├── daily_climate/
│   │   ├── monthly_forcings/
│   │   └── annual_forcings/
│   │
│   ├── features/
│   │   ├── train/
│   │   └── test_ssp245/
│   │
│   ├── mlflow/
│   │
│   └── submission_work/
│
├── climx_eda_phase1/
├── climx_eda_phase2/
├── climx_eda_phase3/
├── climx_eda_phase4/
├── climx_eda_phase4_1/
│
└── climx_eda_archive.zip
```

The exact files within each EDA directory are retained in the consolidated ZIP archive.

The original competition input files remain under:

```text
/kaggle/input/competitions/climx-main-track/
```

Processed outputs are written under `/kaggle/working/`.

---

# 17. Final Results Summary

The project progressed from raw climate-model data to an integrated climate emulation and climate-index estimation pipeline.

### Completed and measured

- NetCDF ingestion and calendar handling.
- Unit normalization.
- DuckDB-based data engineering.
- Parquet conversion.
- Daily climate and forcing alignment.
- Feature-table integrity checks.
- Five EDA phases.
- Spatial and temporal climate diagnostics.
- Feature engineering.
- Scenario-transfer validation.
- LightGBM, CatBoost, and ExtraTrees benchmarks.
- Residual CNN development.
- MultiScale CNN development.
- Aligned ExtraTrees–CNN comparison.
- Target-specific ensemble optimization.
- SSP245 daily prediction generation.
- Daily prediction integrity checks.
- Consolidation of EDA directories into a ZIP archive.

### Quantitative modeling highlights

Best reported aligned ensemble NSE:

| Target | NSE |
|---|---:|
| tas | 0.983985 |
| tasmax | 0.982702 |
| tasmin | 0.985025 |
| pr | 0.434683 |
| huss | 0.977936 |
| psl | 0.693393 |
| sfcWind | 0.676269 |

These are SSP370 validation results, not official competition leaderboard scores.

### Submission pipeline status

The annual-index derivation and full-resolution reconstruction pipeline was developed, including a correction for a Southern Hemisphere GSL mask broadcasting error.

However, the final submission file should only be considered complete after the full-resolution interpolation, row mapping, annual index validation, Parquet read-back, and output checks have all been successfully executed.

No official leaderboard score is claimed in this report.

---

# 18. Conclusion

ClimX was approached as a climate-science and machine-learning problem rather than a conventional tabular prediction task.

The work began with climate data engineering and extensive historical diagnostics, proceeded through scenario-aware feature construction and classical/deep learning benchmarks, and culminated in a complementary ExtraTrees–CNN ensemble.

The EDA findings informed the model design by demonstrating spatial heterogeneity, temporal dependence, and non-Gaussian climate variability.

The ensemble achieved strong validation performance for temperature and humidity, while precipitation and other meteorological variables remained more difficult to reconstruct.

The final stage translates predicted daily climate trajectories into annual climate-extreme indices using established mathematical definitions, followed by spatial reconstruction to the apparent competition submission resolution.

The central methodological distinction is that **accurate climate-index estimation depends on both the mathematical definitions and the fidelity of the underlying daily climate reconstruction**.

This project therefore treats model validation, physical consistency, temporal behavior, spatial resolution, and index-definition compatibility as integral parts of the prediction pipeline.

---

**Project:** ClimX — NorESM2-MM Climate Emulation  
**Scenario:** SSP2-4.5 (SSP245)  
**Historical analysis:** 1850–2013  
**Forecast period:** 2015–2100  
**Spatial training resolution:** 12 × 18  
**Submission target:** 15 annual climate indices  
**Primary tools:** Python, Xarray, cftime, DuckDB, Parquet, NumPy, Pandas, Scikit-learn, LightGBM, CatBoost, TensorFlow, MLflow, SciPy  
**EDA archive:** `climx_eda_archive.zip`
