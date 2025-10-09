# Equity Fundamentals vs Stock Price Analysis

## Project Overview
This repository delivers the internship assignment requiring correlation and regression analysis between Indian IT companies' stock prices and fundamental metrics derived from historical financial statements.

## Data Pipeline Summary
1. **Data Ingestion**
   - Loaded price history (sheet 1) and fundamentals (sheet 2) from the provided Excel workbook.
   - Extracted company metadata (name, ISIN, exchange ticker, identifier) to align price and fundamental data.
2. **Data Cleaning**
   - Converted price date column to `datetime` and coerced numeric values for each company identifier.
   - Transformed annual fundamentals into long format and pivoted to obtain `sales`, `ebitda`, and `pat` per ticker and year.
3. **Feature Engineering**
   - Calculated year-on-year growth for `sales`, `ebitda`, and `pat`.
   - Computed `ebitda` and `pat` margins, followed by first differences to obtain margin changes.
   - Filtered out years lacking complete feature coverage.
4. **Data Alignment**
   - Resampled daily stock prices to annual averages to match the fundamentals' cadence.
   - Merged price and engineered features on ticker and year.
5. **Correlation Analysis**
   - Computed Pearson correlation coefficients between stock price and each engineered feature per company.
   - Exported company-level correlation tables and bar plots.
6. **Regression Analysis**
   - Standardized predictors and fitted ordinary least squares (OLS) models using `statsmodels` for each company.
   - Recorded coefficients, standard errors, p-values, and information criteria (AIC/BIC).
   - Identified top three predictors by lowest p-value.
7. **Visualization & Reporting**
   - Generated correlation bar charts per company and an R² line chart across companies.
   - Exported consolidated CSV tables summarizing regression results and detailed coefficients.

## Repository Structure
```
intern_assignment_repo/
├── Intern test 2 - correlation regression - Copy.xls
├── analysis.py
├── outputs/
│   ├── correlation_matrix.csv
│   ├── regression_summary.csv
│   ├── regression_detailed.csv
│   ├── r_squared_per_company.png
│   ├── corr_<ticker>.png
│   └── correlation_matrices/
│       └── <ticker>_correlation.csv
└── README.md
```

## Execution
Run the full workflow with:
```powershell
python "u:\assignment-Tilak\analysis.py"
```
Outputs are written to `u:\assignment-Tilak\outputs`.

## Key Findings
- Stock prices exhibit moderate negative correlations with most growth features, indicating sensitivity to slowdown in fundamentals.
- TCS and HCL Technologies show relatively stronger explanatory power (R² ≈ 0.53–0.63) compared with peers.
- PAT growth and margin change frequently surface among the statistically significant predictors, highlighting profit momentum as a key driver.

## Dependencies
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- statsmodels
- xlrd

Install missing packages via `pip install -r requirements.txt` if you create one, or install individually using `pip`.