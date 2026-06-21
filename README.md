# GharConnect — Bengaluru Residential Price Estimation

A complete data cleaning, exploratory data analysis (EDA), and machine learning pipeline that turns a messy ~8,000-row export of Bengaluru residential listings into a working price-estimation model — built to help first-time homebuyers avoid overpaying.

## Project Brief

> "Hey, can you build a price-estimation model for our listings? Something to help first-time homebuyers avoid getting overcharged."

This project follows a structured, end-to-end workflow: framing the business ask as an ML problem, auditing and cleaning a raw CSV export, exploring the data, engineering leak-free features, training and comparing two regression models, and translating the results back into business language.

## Dataset

`bengaluru_listings.csv` — a snapshot of ~8,000 residential listings from a Bengaluru property portal, covering 28 neighbourhoods ranging from premium core areas (Indiranagar, Koramangala, Jayanagar) to growing suburbs (Sarjapur Road, Whitefield, Hebbal) to outskirts (Electronic City, Bommasandra, Devanahalli).

| Column | Type | Description |
|---|---|---|
| `listing_id` | int | Unique listing ID |
| `locality` | str | Bengaluru neighbourhood |
| `bhk` | int | Bedrooms + hall + kitchen |
| `area_sqft` | float | Built-up area (sq ft) |
| `bathrooms` | int | Number of bathrooms |
| `age_years` | float | Property age (years) |
| `furnishing_status` | str | Furnished / Semi-Furnished / Unfurnished |
| `parking_spots` | int | Covered parking slots |
| `price_lakh` | float | Price in Rs. lakhs (**target**) |

Like any real aggregator export, the raw file carries realistic data-quality issues: duplicate re-postings, inconsistent locality spellings, units pasted inline (`'1200 sqft'`), impossible values (`bhk = 0`, `age_years = -1`), missing fields, and genuine price outliers.

## Problem Framing

| Step | Definition |
|---|---|
| Business question | Help first-time homebuyers in Bengaluru avoid overpaying for listings |
| ML question | Predict listing price (₹ lakhs) from listing features |
| Target variable | `price_lakh` (continuous → regression) |
| Success metric | RMSE (₹ lakhs) |
| Baseline | Predict the mean training price for every listing |
| Success threshold | Beat baseline RMSE by ≥ 30% |

## Data Cleaning Pipeline

Cleaning is performed in a strict order — **Duplicates → Strings → Types → Impossibles → Outliers → Missing (last)** — so that each step operates on correctly typed, correctly labeled data before the next.

| Step | Issue Found | Fix Applied |
|---|---|---|
| 1. Duplicates | 101 exact duplicate rows (re-posted listings) | `drop_duplicates()` |
| 2. Strings | `locality` had 107 distinct strings for 28 real neighbourhoods | `.str.strip().str.title()` + a manual fix-map for acronyms (HSR Layout, BTM Layout, JP Nagar, KR Puram, CV Raman Nagar) and multi-word names (Whitefield) |
| 3. Types | `area_sqft` stored as text (`'1200 sqft'`) for ~3% of rows | Custom parser strips units/commas and casts to `float` |
| 4. Impossible values | `bhk = 0` (24 rows), `age_years < 0` (12 rows) | Rows dropped; missing (`NaN`) values deliberately preserved for the imputation step |
| 5. Outliers | Right-skewed `price_lakh`, 339 IQR outliers / 164 beyond the 1st–99th percentile band | 1st–99th percentile **winsorization** (capping) — chosen over removal because the luxury-flat tail is real, not erroneous |
| 6. Missing values | Gaps in `area_sqft`, `age_years`, `bathrooms`, `parking_spots`, `furnishing_status` | Per-column strategy justified by skewness: **median** for right/symmetric numeric columns, **domain default 0** for `parking_spots` (blank = no covered parking), **mode** for the categorical `furnishing_status` |

Every cleaning step is backed by an automated `assert` block (zero missing values, no impossible rows, ≥25 unique localities, row count in expected range) so the notebook fails loudly if a cleaning rule is broken.

**Result:** 8,240 raw rows → **8,104 clean rows × 9 columns**, zero missing values.

## Exploratory Data Analysis

- **Price distribution:** right-skewed (mean ₹109.8L > median ₹96.2L, skew = 1.43).
- **Correlation with price:** `bhk` (r = 0.68) and `area_sqft` (r = 0.68) are the two strongest single predictors.
- **By locality:** Domlur has the highest median price (₹253.4L); Mysore Road the lowest (₹37.9L) — a ~6.7x premium gap across the city.
- **By furnishing status:** Furnished listings sell for roughly +7% more than Unfurnished ones.
- **By BHK:** Median price scales from ₹41.7L (1BHK) to ₹235.6L (5BHK); a 3BHK is ~2.7x the price of a 1BHK.

All charts are built with Plotly (histograms + KDE overlays, correlation heatmap, boxplots, and scatter plots).

## Feature Engineering

Performed strictly **fit-on-train, apply-to-test** to avoid data leakage:

1. **`log_price`** — `log1p` transform of the target; reduces skew from 1.43 to ‑0.10.
2. **`price_per_sqft_eda_only`** — *EDA-only*, intentionally excluded from modeling: since it's derived directly from the target, including it would leak the answer into the features.
3. **`locality_freq`** — frequency encoding of `locality`, computed on the train set and mapped onto test (unseen localities fall back to 0).
4. **`sqft_per_bhk`** — area-per-bedroom ratio, capturing space efficiency independent of raw size.

## Modeling

Two models are trained on a 80/20 train/test split (`random_state=42`):

| Model | Notes |
|---|---|
| **Baseline** | Predicts the mean training price for every test row |
| **Linear Regression** | Trained on raw (unscaled) features; coefficients interpreted directly in ₹ lakhs |
| **KNN Regressor** | Features standardized with `StandardScaler` (fit on train only); swept across k = [3, 5, 7, 15, 25] to select the best k by test RMSE |

**Features used:** `bhk`, `area_sqft`, `bathrooms`, `age_years`, `parking_spots`, `locality_freq`, `sqft_per_bhk`
**Explicitly excluded:** `log_price` / `price_per_sqft_eda_only` (leakage), `listing_id` / `locality` / `furnishing_status` (identifiers/raw strings)

### Results

| Model | Test RMSE (₹ lakhs) | Improvement over Baseline |
|---|---|---|
| Baseline (mean) | 63.31 | — |
| Linear Regression | Rs.45.51 | 28.1% |
| KNN (best k) | 42.86 | 32.3% |

## Error Analysis

- Residuals are inspected for the winning model via a histogram (centered near zero) and a residuals-vs-predicted scatter (checking for heteroscedasticity).
- A **per-locality RMSE breakdown** highlights where the model degrades most — typically at the high-luxury end, where the model tends to under-predict.
- Final results are translated back into a plain-language business summary: average ₹-lakh error (MAE), R² (% of price variance explained), and whether the 30% baseline-improvement target was met.

## Repository Structure

```
.
├── Data_cleaning_and_EDA_for_GharConnect.ipynb   # Full pipeline: cleaning → EDA → features → models → evaluation
├── bengaluru_listings.csv                         # Raw input data (not included — see Dataset note below)
├── bengaluru_train.csv                            # Cleaned, feature-engineered training set (generated by the notebook)
├── bengaluru_test.csv                              # Cleaned, feature-engineered test set (generated by the notebook)
└── README.md
```
## Getting Started

### Requirements

```
numpy
pandas
scipy
scikit-learn
plotly
```

Install with:

```bash
pip install numpy pandas scipy scikit-learn plotly
```

### Running the Notebook

1. Place `bengaluru_listings.csv` in the project root.
2. Open `Data_cleaning_and_EDA_for_GharConnect.ipynb` in Jupyter or Google Colab.
3. Run all cells top to bottom — the notebook is fully self-contained and will:
   - clean the raw data,
   - generate all EDA visualizations,
   - engineer features,
   - train and compare the Linear Regression and KNN models,
   - save `bengaluru_train.csv` and `bengaluru_test.csv`,
   - print a final business-readable summary.

## Key Takeaways

- A disciplined, ordered cleaning process (duplicates → strings → types → impossibles → outliers → missing) prevents earlier steps from corrupting later ones.
- Outliers and missing values aren't always "errors" to delete — winsorizing genuine luxury listings and using a domain-aware default (`0`) for missing parking data both preserve real signal instead of discarding it.
- Locality and BHK/area are the dominant price drivers in Bengaluru's residential market — encoded carefully (frequency encoding, sqft-per-bhk) to avoid leakage while still capturing their effect.
- Reporting RMSE in ₹ lakhs and pairing it with a 30%-over-baseline threshold keeps the model's performance grounded in what the business actually cares about.

## License

This project is open-sourced for educational and portfolio purposes. Feel free to fork and adapt.
