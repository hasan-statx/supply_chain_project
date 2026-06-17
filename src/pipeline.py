"""
Supply Chain Demand Forecasting & Inventory Optimization Pipeline
=================================================================
Author : Hasan Mahmud Sujan
Purpose: Predict weekly product demand per warehouse and compute
         optimal reorder points + order quantities to minimize
         stockout risk and holding cost.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib, os, json
from datetime import datetime

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
import xgboost as xgb
import lightgbm as lgb

# ── paths ──────────────────────────────────────────────────────────────────
BASE   = '/home/claude/supply_chain_project'
DATA   = f'{BASE}/data/supply_chain_data.csv'
OUT    = f'{BASE}/outputs'
MDL    = f'{BASE}/models'
os.makedirs(OUT, exist_ok=True)
os.makedirs(MDL, exist_ok=True)

COLORS = ['#1F4E79','#2E75B6','#70AD47','#ED7D31','#FFC000','#A9D18E']
sns.set_theme(style='whitegrid', palette=COLORS)

# ══════════════════════════════════════════════════════════════════════════
# 1. LOAD & PREP
# ══════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  SUPPLY CHAIN FORECASTING & INVENTORY OPTIMIZATION PIPELINE")
print("=" * 65)

df = pd.read_csv(DATA, parse_dates=['week'])
df = df.dropna(subset=['demand_lag1'])          # remove rows without lags
print(f"\n[1] Data loaded: {df.shape[0]:,} rows, {df.shape[1]} features")
print(f"    Date range : {df['week'].min().date()} → {df['week'].max().date()}")
print(f"    Products   : {df['product_id'].nunique()}  |  Warehouses: {df['warehouse'].nunique()}")

# Encode categoricals
le_prod = LabelEncoder()
le_wh   = LabelEncoder()
df['product_enc']   = le_prod.fit_transform(df['product_id'])
df['warehouse_enc'] = le_wh.fit_transform(df['warehouse'])

FEATURES = [
    'product_enc','warehouse_enc',
    'month','quarter','week_of_year','year',
    'is_monsoon','is_peak','promo_flag',
    'demand_lag1','demand_lag2','demand_lag4','demand_lag8','demand_lag12',
    'demand_roll_mean_4w','demand_roll_mean_8w','demand_roll_mean_12w',
    'demand_roll_std_4w','demand_roll_std_8w','demand_roll_std_std_12w' if False else 'demand_roll_std_12w',
    'unit_price','lead_time_days','holding_cost_pct',
]
FEATURES = [f for f in FEATURES if f in df.columns]
TARGET   = 'demand'

# Fill NaNs in lag/rolling features with forward-fill then median
df[FEATURES] = (
    df.groupby(['product_id','warehouse'])[FEATURES]
      .transform(lambda x: x.ffill().fillna(x.median()))
)
df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())

# ══════════════════════════════════════════════════════════════════════════
# 2. TIME-SERIES CROSS-VALIDATION
# ══════════════════════════════════════════════════════════════════════════
print("\n[2] Time-series cross-validation (5 folds) …")

# Sort by week for time-series split
df_sorted = df.sort_values('week').reset_index(drop=True)
X = df_sorted[FEATURES]
y = df_sorted[TARGET]

tscv = TimeSeriesSplit(n_splits=5)

models = {
    'Ridge'           : Ridge(alpha=10),
    'RandomForest'    : RandomForestRegressor(n_estimators=200, max_depth=10,
                                              min_samples_leaf=5, n_jobs=-1, random_state=42),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                  max_depth=5, random_state=42),
    'XGBoost'         : xgb.XGBRegressor(n_estimators=300, learning_rate=0.05,
                                          max_depth=6, subsample=0.8,
                                          colsample_bytree=0.8, random_state=42,
                                          verbosity=0),
    'LightGBM'        : lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                           max_depth=6, num_leaves=40,
                                           random_state=42, verbosity=-1),
}

cv_results = {name: {'mae': [], 'rmse': [], 'r2': []} for name in models}

for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        cv_results[name]['mae'].append(mean_absolute_error(y_val, preds))
        cv_results[name]['rmse'].append(np.sqrt(mean_squared_error(y_val, preds)))
        cv_results[name]['r2'].append(r2_score(y_val, preds))

cv_summary = pd.DataFrame({
    name: {
        'MAE'  : np.mean(v['mae']),
        'RMSE' : np.mean(v['rmse']),
        'R²'   : np.mean(v['r2']),
    }
    for name, v in cv_results.items()
}).T.round(3)

print("\n  Cross-validation results:")
print(cv_summary.to_string())

best_model_name = cv_summary['MAE'].idxmin()
print(f"\n  ✔ Best model: {best_model_name} (lowest MAE)")

# ══════════════════════════════════════════════════════════════════════════
# 3. TRAIN BEST MODEL ON FULL DATA
# ══════════════════════════════════════════════════════════════════════════
print(f"\n[3] Training {best_model_name} on full dataset …")

# Hold out last 12 weeks as final test
cutoff = df_sorted['week'].max() - pd.Timedelta(weeks=12)
train_df = df_sorted[df_sorted['week'] <= cutoff]
test_df  = df_sorted[df_sorted['week'] >  cutoff]

X_train, y_train = train_df[FEATURES], train_df[TARGET]
X_test,  y_test  = test_df[FEATURES],  test_df[TARGET]

best_model = models[best_model_name]
best_model.fit(X_train, y_train)
test_preds = best_model.predict(X_test)

test_mae  = mean_absolute_error(y_test, test_preds)
test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
test_r2   = r2_score(y_test, test_preds)

print(f"  Hold-out test  →  MAE: {test_mae:.1f}  |  RMSE: {test_rmse:.1f}  |  R²: {test_r2:.3f}")

joblib.dump(best_model, f'{MDL}/best_model.pkl')
joblib.dump(le_prod,    f'{MDL}/label_encoder_product.pkl')
joblib.dump(le_wh,      f'{MDL}/label_encoder_warehouse.pkl')
print(f"  Model saved → {MDL}/best_model.pkl")

# ══════════════════════════════════════════════════════════════════════════
# 4. INVENTORY OPTIMIZATION (EOQ + SAFETY STOCK)
# ══════════════════════════════════════════════════════════════════════════
print("\n[4] Computing optimal reorder points & order quantities …")

test_df = test_df.copy()
test_df['predicted_demand'] = test_preds

# Per product-warehouse: annualised metrics
SERVICE_LEVEL_Z = 1.645   # 95% service level

inv_records = []
for (pid, wh), grp in test_df.groupby(['product_id', 'warehouse']):
    info     = df[df['product_id'] == pid].iloc[0]
    ann_dem  = grp['demand'].mean() * 52              # annualised
    dem_std  = grp['demand'].std()                    # weekly std
    lead_t   = info['lead_time_days'] / 7             # weeks
    price    = info['unit_price']
    hc_pct   = info['holding_cost_pct']
    order_cost = price * 0.02 * 52                    # ~2% of annual value

    # Economic Order Quantity
    eoq = np.sqrt(2 * ann_dem * order_cost / (price * hc_pct)) if ann_dem > 0 else 0

    # Safety Stock  = z * σ_demand * √lead_time
    safety_stock = SERVICE_LEVEL_Z * dem_std * np.sqrt(lead_t)

    # Reorder Point = demand during lead time + safety stock
    rop = (grp['demand'].mean() * lead_t) + safety_stock

    # Current avg weekly lost sales
    lost_rev = grp['lost_revenue'].sum()

    inv_records.append({
        'product_id'         : pid,
        'product_name'       : info['product_name'],
        'warehouse'          : wh,
        'avg_weekly_demand'  : round(grp['demand'].mean(), 1),
        'demand_std_weekly'  : round(dem_std, 1),
        'lead_time_weeks'    : round(lead_t, 2),
        'EOQ_units'          : int(round(eoq)),
        'safety_stock_units' : int(round(safety_stock)),
        'reorder_point_units': int(round(rop)),
        'unit_price_bdt'     : price,
        'lost_revenue_test_bdt': int(lost_rev),
    })

inv_df = pd.DataFrame(inv_records).sort_values('lost_revenue_test_bdt', ascending=False)
inv_df.to_csv(f'{OUT}/inventory_recommendations.csv', index=False)
print(f"  Saved → {OUT}/inventory_recommendations.csv")
print(inv_df[['product_name','warehouse','EOQ_units','safety_stock_units',
              'reorder_point_units','lost_revenue_test_bdt']].head(8).to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════
# 5. VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════
print("\n[5] Generating charts …")

fig = plt.figure(figsize=(18, 20))
fig.patch.set_facecolor('white')
gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.30)

# ── 5a: CV model comparison ──
ax1 = fig.add_subplot(gs[0, 0])
cv_plot = cv_summary[['MAE','RMSE']].reset_index()
x = np.arange(len(cv_plot))
w = 0.35
ax1.bar(x - w/2, cv_plot['MAE'],  width=w, label='MAE',  color=COLORS[0])
ax1.bar(x + w/2, cv_plot['RMSE'], width=w, label='RMSE', color=COLORS[1])
ax1.set_xticks(x); ax1.set_xticklabels(cv_plot['index'], rotation=20, ha='right')
ax1.set_title('Model Comparison — CV Error (lower = better)', fontweight='bold')
ax1.set_ylabel('Units'); ax1.legend()
ax1.axvline(cv_plot[cv_plot['index'] == best_model_name].index[0], color='red', ls='--', lw=1.5, alpha=0.6)

# ── 5b: R² bar chart ──
ax2 = fig.add_subplot(gs[0, 1])
ax2.bar(cv_summary.index, cv_summary['R²'], color=COLORS[2])
ax2.set_ylim(0, 1); ax2.set_ylabel('R²')
ax2.set_title('Model R² Score (5-fold CV)', fontweight='bold')
ax2.tick_params(axis='x', rotation=20)
for i, v in enumerate(cv_summary['R²']):
    ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

# ── 5c: Actual vs Predicted (best product-warehouse pair) ──
ax3 = fig.add_subplot(gs[1, :])
sample = test_df[
    (test_df['product_id'] == 'P001') &
    (test_df['warehouse'] == 'Dhaka-Central')
].sort_values('week')
ax3.plot(sample['week'], sample['demand'],          label='Actual Demand',    color=COLORS[0], lw=2)
ax3.plot(sample['week'], sample['predicted_demand'],label='Predicted Demand', color=COLORS[2], lw=2, ls='--')
ax3.fill_between(sample['week'],
                 sample['predicted_demand'] * 0.9,
                 sample['predicted_demand'] * 1.1,
                 alpha=0.15, color=COLORS[2], label='±10% band')
ax3.set_title('Actual vs Predicted — Cement Bag 50kg | Dhaka-Central (Hold-out 12 weeks)',
              fontweight='bold')
ax3.set_xlabel('Week'); ax3.set_ylabel('Units')
ax3.legend()

# ── 5d: Feature importance ──
ax4 = fig.add_subplot(gs[2, 0])
if hasattr(best_model, 'feature_importances_'):
    fi = pd.Series(best_model.feature_importances_, index=FEATURES).nlargest(12)
    fi.sort_values().plot(kind='barh', ax=ax4, color=COLORS[1])
    ax4.set_title(f'Feature Importance — {best_model_name}', fontweight='bold')
    ax4.set_xlabel('Importance score')
else:
    ax4.text(0.5, 0.5, 'Feature importance\nnot available for Ridge',
             ha='center', va='center', transform=ax4.transAxes)
    ax4.set_title('Feature Importance', fontweight='bold')

# ── 5e: Residual distribution ──
ax5 = fig.add_subplot(gs[2, 1])
residuals = y_test.values - test_preds
ax5.hist(residuals, bins=40, color=COLORS[3], edgecolor='white', alpha=0.85)
ax5.axvline(0, color='red', lw=1.5)
ax5.set_title('Residual Distribution (Hold-out Test)', fontweight='bold')
ax5.set_xlabel('Actual − Predicted (units)'); ax5.set_ylabel('Frequency')

# ── 5f: Top lost-revenue opportunities ──
ax6 = fig.add_subplot(gs[3, :])
top_lost = inv_df.head(10).copy()
top_lost['label'] = top_lost['product_name'].str[:18] + ' | ' + top_lost['warehouse']
bars = ax6.barh(top_lost['label'], top_lost['lost_revenue_test_bdt'] / 1e6,
                color=COLORS[4])
ax6.set_xlabel('Lost Revenue (BDT million, 12-week hold-out)')
ax6.set_title('Top 10 Stockout Revenue Leakage by Product–Warehouse',
              fontweight='bold')
for bar, val in zip(bars, top_lost['lost_revenue_test_bdt']):
    ax6.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
             f'৳{val/1e6:.2f}M', va='center', fontsize=8)
ax6.invert_yaxis()

fig.suptitle('Supply Chain Demand Forecasting & Inventory Optimization\nHasan Mahmud Sujan',
             fontsize=15, fontweight='bold', y=0.98, color=COLORS[0])

plt.savefig(f'{OUT}/pipeline_results.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print(f"  Chart saved → {OUT}/pipeline_results.png")

# ══════════════════════════════════════════════════════════════════════════
# 6. MODEL CARD  (documentation — key for corporate roles)
# ══════════════════════════════════════════════════════════════════════════
model_card = {
    "model_name"       : f"Supply Chain Demand Forecaster — {best_model_name}",
    "version"          : "1.0.0",
    "date_trained"     : datetime.today().strftime('%Y-%m-%d'),
    "owner"            : "Hasan Mahmud Sujan",
    "objective"        : "Predict weekly product demand per warehouse to drive inventory replenishment decisions",
    "data_period"      : f"{df['week'].min().date()} to {cutoff.date()}",
    "target_variable"  : "demand (weekly units per product-warehouse)",
    "features_used"    : FEATURES,
    "algorithm"        : best_model_name,
    "validation_method": "TimeSeriesSplit (5-fold)",
    "cv_performance"   : cv_summary.loc[best_model_name].to_dict(),
    "holdout_performance": {
        "MAE" : round(test_mae, 2),
        "RMSE": round(test_rmse, 2),
        "R2"  : round(test_r2, 3),
    },
    "inventory_method" : {
        "EOQ"         : "Economic Order Quantity formula (sqrt(2DS/H))",
        "safety_stock": "z × σ_demand × √lead_time  (z=1.645 for 95% service level)",
        "reorder_point": "demand_during_lead_time + safety_stock",
    },
    "assumptions"      : [
        "Demand follows a stationary distribution within each product-warehouse pair",
        "Lead times are fixed (deterministic)",
        "Holding cost is a fixed percentage of unit price",
        "Lost sales fraction estimated at 40% of demand when stockout occurs",
    ],
    "limitations"      : [
        "Does not model supplier constraints or capacity caps",
        "Promotions are flagged but not forward-scheduled",
        "Model requires weekly retraining as new data arrives",
        "Monsoon/peak seasonality patterns may shift with climate change",
    ],
    "retraining_trigger": "MAE drift > 15% vs baseline OR every 8 weeks",
    "outputs"          : [
        "inventory_recommendations.csv — EOQ, safety stock, reorder point per SKU-location",
        "pipeline_results.png          — model diagnostics & business charts",
        "best_model.pkl                — serialised model for inference",
    ]
}

with open(f'{OUT}/model_card.json', 'w') as f:
    json.dump(model_card, f, indent=2)
print(f"  Model card saved → {OUT}/model_card.json")

# ══════════════════════════════════════════════════════════════════════════
# 7. MANAGEMENT SUMMARY  (business recommendation printout)
# ══════════════════════════════════════════════════════════════════════════
total_lost  = inv_df['lost_revenue_test_bdt'].sum()
top3        = inv_df.head(3)

print("\n" + "=" * 65)
print("  MANAGEMENT SUMMARY")
print("=" * 65)
print(f"\n  Model : {best_model_name}  |  Test R² = {test_r2:.3f}  |  MAE = {test_mae:.1f} units/week")
print(f"\n  Total estimated lost revenue (12-week hold-out) : ৳{total_lost:,.0f}")
print("\n  Top 3 high-priority reorder interventions:")
for _, row in top3.iterrows():
    print(f"    • {row['product_name'][:22]:22s} | {row['warehouse']:15s}"
          f"  → EOQ: {row['EOQ_units']:>5} units | ROP: {row['reorder_point_units']:>4} units"
          f" | Lost rev: ৳{row['lost_revenue_test_bdt']:>8,.0f}")

print(f"\n  Recommended actions:")
print( "    1. Implement EOQ-based replenishment orders immediately for top-3 SKUs")
print( "    2. Set system alerts at reorder point levels in ERP/WMS")
print( "    3. Schedule model retraining every 8 weeks or on MAE drift >15%")
print( "    4. Expand to promotional calendar integration in v1.1")
print("\n" + "=" * 65)
print("  Pipeline complete. All outputs saved to:", OUT)
print("=" * 65)
