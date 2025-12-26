# RoadSense: Accident Severity Risk Modeling (ETIQ Kaggle)

## Overview
RoadSense predicts whether a road accident is **Lethal** or **NonLethal** using the ETIQ RoadSense Kaggle dataset. The goal is to support **risk-aware decision making** (for example, prioritizing emergency response) by identifying rare high-severity cases early.

Kaggle competition: https://www.kaggle.com/competitions/etiq-roadsense

Team: Vaibhav Sankaran, Sharan Giri

---

## Problem
- Task: Binary classification (Lethal vs NonLethal)
- Metric: Macro F1-Score (equal weight to both classes)
- Key challenge: Severe class imbalance (~17:1, Lethal ~5.1%)

---

## Dataset
The dataset is relational and distributed across 4 tables (8 CSVs total):

- accidents: primary table (labels + time/location/conditions)
- places: road and environment attributes
- users: driver/passenger attributes (multiple users per accident)
- vehicles: vehicle attributes (multiple vehicles per accident)

Train size: 52,004 accidents  
Test size: 5,779 accidents

Because each accident can include multiple users/vehicles, the workflow aggregates the relational tables to produce one row per AccidentId for modeling.

---

## Approach (What we built)
### 1) Data engineering and cleaning
- Standardized inconsistent categorical formats (Light/Weather casing, Gender encodings)
- Parsed messy date/time formats and extracted temporal features (DayOfWeek, Month, Hour)
- Removed high-missing columns (for example, RoadSecNumber ~99% missing)
- Deduplicated places records (2,600 duplicate AccidentId rows)

### 2) Relational aggregation (1:N -> 1:1)
Created risk-oriented aggregates per AccidentId:
- Users (people): counts, age stats, safety device usage, vulnerable road-user flags
- Vehicles: vehicle count, vulnerable/heavy vehicle flags, obstacle impact indicators

### 3) Imbalance-aware modeling
- Trained XGBoost with class weighting (scale_pos_weight ~17) to prioritize minority (Lethal) detection
- Used stratified train/validation splits to preserve the real-world class ratio
- Tuned the decision threshold to improve Lethal detection while optimizing Macro F1

### 4) Risk scoring output
Converted model probabilities into a lethality risk score to rank accidents by severity risk (useful for prioritization workflows).

---

## Results
- Validation: Macro F1 = 0.6048 (imbalance-aware XGBoost + threshold tuning)
- Kaggle (Private Leaderboard): Rank #14 (score 0.3130)

Note: leaderboard score reflects hidden test evaluation in the competition environment.

---

## Tech Stack
- Python, Pandas, NumPy
- scikit-learn (splits, metrics, preprocessing)
- XGBoost
- imbalanced-learn (exploration of resampling strategies)
- Matplotlib (EDA/visualizations)

---

## Repository Guide
Typical contents in this project:
- ML_Project(ETIQ ROAD SENSE).ipynb  : end-to-end pipeline (EDA -> preprocessing -> training -> submission)
- data/                               : Kaggle CSVs (not committed if large)
- outputs/                            : figures, artifacts, predictions

---

## How to run (local)
1) Download data from Kaggle:
   https://www.kaggle.com/competitions/etiq-roadsense/data

2) Place CSVs under a local folder (example: data/)

3) Open and run the notebook:
   - ML_Project(ETIQ ROAD SENSE).ipynb

---

## Key Learnings
- Relational aggregation is critical for tabular ML when the dataset is normalized (1:N tables).
- Imbalanced classification needs realistic validation; leakage (for example, applying SMOTE before splitting) can produce misleading scores.
- Threshold tuning can improve minority-class detection without changing the model architecture.

---

## Future Improvements
- Geographic and time-aware validation (region-based CV, temporal splits)
- Stronger categorical handling (target encoding / embeddings for high-cardinality fields)
- Model stacking (XGBoost + RandomForest/LightGBM) and probability calibration
