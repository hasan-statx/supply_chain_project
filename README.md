# Supply Chain Demand Forecasting & Inventory Optimization

**Author:** Hasan Mahmud Sujan  
**Stack:** Python · scikit-learn · XGBoost · LightGBM · pandas · matplotlib  
**Domain:** FMCG / Building Materials / Multi-warehouse Supply Chain

---

## Business Problem

Stockouts in multi-warehouse supply chains cause direct revenue loss and erode customer trust. This project builds an **end-to-end ML pipeline** that:

1. **Forecasts weekly product demand** per warehouse using historical sales patterns, seasonality, promotions, and lag features
2. **Computes optimal reorder points and order quantities** (EOQ + Safety Stock) to achieve 95% service level while minimising holding costs
3. **Quantifies lost-revenue leakage** to prioritise replenishment interventions for management

---

## Dataset

Synthetic but realistic FMCG/building-materials supply chain:
- **5 products** (Cement, Steel Rod, Paint, Ceramic Tile, PVC Pipe)
- **5 warehouses** across Bangladesh (Dhaka, Chittagong, Sylhet, Rajshahi, Khulna)
- **4 years** of weekly data (2021–2024) — 5,200+ records
- Features: demand, actual sales, lost sales, stockout flags, promotions, prices, lead times

---

## Pipeline Architecture

```
Raw Data
   │
   ├─ Feature Engineering
   │     ├── Lag features (1, 2, 4, 8, 12 weeks)
   │     ├── Rolling mean & std (4w, 8w, 12w)
   │     ├── Seasonality flags (monsoon, peak construction)
   │     └── Label encoding (product, warehouse)
   │
   ├─ Model Training (TimeSeriesSplit CV — 5 folds)
   │     ├── Ridge Regression (baseline)
   │     ├── Random Forest
   │     ├── Gradient Boosting  ← Best model
   │     ├── XGBoost
   │     └── LightGBM
   │
   ├─ Inventory Optimization
   │     ├── Economic Order Quantity (EOQ)
   │     ├── Safety Stock (95% service level, z = 1.645)
   │     └── Reorder Point = demand_during_lead_time + safety_stock
   │
   └─ Outputs
         ├── inventory_recommendations.csv
         ├── pipeline_results.png  (6-panel diagnostic chart)
         └── model_card.json       (full documentation)
```

---

## Results

| Metric | Value |
|--------|-------|
| Best model | Gradient Boosting |
| CV MAE | 36.8 units/week |
| CV R² | 0.920 |
| Hold-out R² | **0.936** |
| Hold-out MAE | 37.5 units/week |

**Estimated lost revenue recovered** (12-week hold-out period): **৳1,544,670**

### Top Priority Interventions

| Product | Warehouse | EOQ (units) | Reorder Point | Lost Revenue |
|---------|-----------|-------------|---------------|--------------|
| Steel Rod 12mm | Dhaka-Central | 474 | 632 | ৳336,000 |
| Steel Rod 12mm | Chittagong | 421 | 489 | ৳147,600 |
| Cement Bag 50kg | Rajshahi | 468 | 535 | ৳140,160 |

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset
python src/generate_data.py

# 3. Run full pipeline
python src/pipeline.py
```

---

## Key Output: Management Summary

The pipeline prints a business-ready summary with:
- Model performance (plain language)
- Total revenue at risk from stockouts
- Top 3 SKU-location pairs needing immediate action
- Specific recommended reorder quantities

---

## Model Documentation

A full `model_card.json` is generated covering:
- Objective, data period, target variable
- Features used, algorithm, validation method
- Performance metrics
- Assumptions, limitations, retraining triggers

---

## Requirements

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
xgboost>=2.0
lightgbm>=4.0
matplotlib>=3.7
seaborn>=0.12
joblib>=1.3
```

---

## Skills Demonstrated

- Time-series cross-validation (avoiding data leakage)
- Feature engineering (lags, rolling stats, seasonality encoding)
- Multi-model comparison with automated selection
- Operations research (EOQ, safety stock, service-level theory)
- Model documentation and business communication
- End-to-end pipeline design (data → model → business recommendation)
