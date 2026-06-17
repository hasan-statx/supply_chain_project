"""
Supply Chain Dataset Generator
Simulates a multi-product, multi-warehouse FMCG supply chain.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

PRODUCTS = {
    'P001': {'name': 'Cement Bag 50kg',     'base_demand': 320, 'price': 480,  'lead_time': 7,  'holding_cost_pct': 0.20},
    'P002': {'name': 'Steel Rod 12mm',       'base_demand': 180, 'price': 1200, 'lead_time': 10, 'holding_cost_pct': 0.18},
    'P003': {'name': 'Paint (Interior 4L)',  'base_demand': 95,  'price': 650,  'lead_time': 5,  'holding_cost_pct': 0.22},
    'P004': {'name': 'Ceramic Tile (sqft)',  'base_demand': 460, 'price': 55,   'lead_time': 8,  'holding_cost_pct': 0.15},
    'P005': {'name': 'PVC Pipe 1inch',       'base_demand': 210, 'price': 180,  'lead_time': 6,  'holding_cost_pct': 0.17},
}

WAREHOUSES = ['Dhaka-Central', 'Chittagong', 'Sylhet', 'Rajshahi', 'Khulna']

def generate_demand_data(start='2021-01-01', end='2024-12-31'):
    dates = pd.date_range(start, end, freq='W-MON')
    records = []

    for pid, pinfo in PRODUCTS.items():
        for wh in WAREHOUSES:
            wh_factor = {'Dhaka-Central': 1.4, 'Chittagong': 1.1, 'Sylhet': 0.75,
                         'Rajshahi': 0.80, 'Khulna': 0.70}[wh]

            for date in dates:
                # Seasonality: construction boom Mar-Jun, Oct-Nov
                month = date.month
                season = (1.25 if month in [3,4,5,6] else
                          1.15 if month in [10,11] else
                          0.75 if month in [7,8] else 1.0)  # monsoon dip

                # Trend: 8% annual growth
                years_since_start = (date - pd.Timestamp(start)).days / 365
                trend = 1 + 0.08 * years_since_start

                # Random noise
                noise = np.random.normal(1.0, 0.12)

                # Promotions: random weeks
                promo = 1.30 if np.random.random() < 0.06 else 1.0

                demand = max(0, int(pinfo['base_demand'] * wh_factor * season * trend * noise * promo))

                # Stockout flag (random ~8% weeks)
                stockout = 1 if np.random.random() < 0.08 else 0
                lost_sales = int(demand * 0.4 * stockout)
                actual_sales = demand - lost_sales

                records.append({
                    'week':           date,
                    'product_id':     pid,
                    'product_name':   pinfo['name'],
                    'warehouse':      wh,
                    'demand':         demand,
                    'actual_sales':   actual_sales,
                    'lost_sales':     lost_sales,
                    'stockout':       stockout,
                    'promo_flag':     int(promo > 1),
                    'unit_price':     pinfo['price'],
                    'lead_time_days': pinfo['lead_time'],
                    'holding_cost_pct': pinfo['holding_cost_pct'],
                })

    df = pd.DataFrame(records)
    df = df.sort_values(['product_id', 'warehouse', 'week']).reset_index(drop=True)
    return df


def add_features(df):
    df = df.copy()
    df['month']        = df['week'].dt.month
    df['quarter']      = df['week'].dt.quarter
    df['week_of_year'] = df['week'].dt.isocalendar().week.astype(int)
    df['year']         = df['week'].dt.year
    df['is_monsoon']   = df['month'].isin([7, 8]).astype(int)
    df['is_peak']      = df['month'].isin([3, 4, 5, 6, 10, 11]).astype(int)

    # Lag features per product-warehouse
    for lag in [1, 2, 4, 8, 12]:
        df[f'demand_lag{lag}'] = (
            df.groupby(['product_id', 'warehouse'])['demand']
              .shift(lag)
        )

    # Rolling stats
    for w in [4, 8, 12]:
        df[f'demand_roll_mean_{w}w'] = (
            df.groupby(['product_id', 'warehouse'])['demand']
              .transform(lambda x: x.shift(1).rolling(w, min_periods=2).mean())
        )
        df[f'demand_roll_std_{w}w'] = (
            df.groupby(['product_id', 'warehouse'])['demand']
              .transform(lambda x: x.shift(1).rolling(w, min_periods=2).std())
        )

    # Revenue
    df['revenue']      = df['actual_sales'] * df['unit_price']
    df['lost_revenue'] = df['lost_sales']   * df['unit_price']

    return df


if __name__ == '__main__':
    df = generate_demand_data()
    df = add_features(df)
    df.to_csv('/home/claude/supply_chain_project/data/supply_chain_data.csv', index=False)
    print(f"Dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(df[['week','product_name','warehouse','demand','actual_sales','stockout']].head(10).to_string())
