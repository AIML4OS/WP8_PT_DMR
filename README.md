# Monthly Remuneration Declaration <br> detection of Editing needs using ML

## Problem Description

Monthly Remuneration Declaration dataset is received monthly from Social Security around the 18th. It contains information about the previous four months; versions $n-1$ to $n-4$. The companies can submit in the following months another version of the data and it’s assumed that the accuracy improves in the latest version.

The possibility to submit a later and different value for the data impacts the process of data collection. It can create an apparent significant change in a month's data that is actually a result of a reporting lag from the previous month. This catch-up effect can create misleading spikes or jumps in the dataset that we would like to avoid.

The obvious solution is imputing. However, this may create an additional problem imputing values in cases where they should in fact be left blank. So, the question we want to address using ML is to support us in the decision of imputation. For missing data, is it really missing or not.  For reported data will it be changed later on and should we impute a value that could minimize the gap.

## Data Input

**Path:** /data/`data_synth.parquet`

| **Variable**                                      | **Description**                                                                                   |
|---------------------------------------------------|---------------------------------------------------------------------------------------------------|
| NIF                                               | Enterprise tax identification number (unique company identifier).                                 |
| ANO_MES_REFERENCIA                                | Reference year and month in YYYYMM format.                                                        |
| DATA_CARREGAMENTO                                 | Data loading date in YYYYMMDD format.                                                             |
| total_rem                                         | Total reported remuneration amount for the reference period.                                      |
| NPS                                               | Number of workers/employees reported to Social Security during the reference period.              |
| versao                                            | Version number of the submitted record for the reference period.                                  |
| n_versoes                                         | Total number of versions submitted for the same enterprise and reference period.                  |
| total_prev                                        | Total remuneration recorded in the previous version of the declaration.                           |
| var_perc                                          | Percentage variation in total remuneration compared with the previous version.                    |
| update_versao                                     | Indicator of whether the current version differs from the previous version (version update flag). |
| update_all                                        | Boolean flag indicating whether any update occurred across submitted versions.                    |
| total_updates                                     | Total number of updates/revisions made to the declaration.                                        |
| first_rem                                         | Total remuneration reported in the first submitted version.                                       |
| last_rem                                          | Total remuneration reported in the latest submitted version.                                      |
| variacao                                          | Absolute change in remuneration between the first and latest submitted versions.                  |
| N3_2024_COD                                       | Geografic code (NUTS3 2024 classification level).                                                 |
| ZONA_FRANCA                                       | Free trade zone indicator.                                                                        |
| STA                                               | Establishment status code.                                                                        |
| SIN                                               | Institutional or entity classification code.                                                      |
| VVN                                               | Annual turnover / sales volume.                                                                   |
| CAE3                                              | Economic activity code (CAE Rev. 3).                                                              |
| CAE3_2D                                           | Two-digit aggregation of the CAE Rev. 3 economic activity code.                                   |
| ano_ref                                           | Reference year.                                                                                   |
| mes_ref                                           | Reference month.                                                                                  |
| date_ref                                          | Reference date corresponding to the first day of the reference month.                             |

Dummy data was generated to allow the code to run. However, since this is only a sample dataset for illustrative purposes, the training and testing steps will not produce consistent metrics across runs, and the EDA results will also vary. The data and results should therefore be considered illustrative only.

## Repository Structure

`/data` a data folder where you can find the dummy data parquet file.

`eda_feature_selection.R` the script code file for exploratory data analysis and feature evaluation.

`wp8_dmr.qmd` the main code quarto file.<br>
The workflow includes data preprocessing, feature engineering, hyperparameter tuning, cross-validation, and model evaluation using multiple classification metrics. Feature importance and probability threshold analyses are also performed to assess predictive performance and support the early identification of declarations with a higher likelihood of subsequent revisions.

## The Process

### Feature Engineering

The feature engineering process incorporates administrative company data, including NACE classifications and turnover, alongside auxiliary variables containing longitudinal information, such as lagged values from previous months, quarters, or years. Descriptive statistics, including the median, are used for missing-value imputation, while dummy variables are created to represent categorical information. Additionally, regularized Generalized Linear Models (GLMs), implemented through the `glmnet` package, are employed for feature selection.

### Machine Learning

The machine learning process involves hyperparameter optimization across different algorithms. For GLMNET models, the model family is tuned using a grid of penalty and mixture parameters. Random Forest and XGBoost models undergo hyperparameter tuning using space-filling grids. Model performance is evaluated using several metrics, including the Area Under the Curve (AUC), accuracy, precision, Matthews Correlation Coefficient (MCC), and Cohen's Kappa.
