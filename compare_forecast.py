
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load the datasets
forecast_df = pd.read_csv("./reports/demand_forecast_20251001_121356/daily_forecast.csv")
actual_df = pd.read_csv("./synthetic_demand_data3_2.csv")

# Convert date columns to datetime
forecast_df['date'] = pd.to_datetime(forecast_df['date'])
actual_df['date'] = pd.to_datetime(actual_df['date'])

# Merge the dataframes
merged_df = pd.merge(forecast_df, actual_df, on=['date', 'product'])

# Create a directory for the plots
output_dir = "./reports/demand_forecast_20251001_103634/plots/comparison"
os.makedirs(output_dir, exist_ok=True)

# Plot for each product
for product in merged_df['product'].unique():
    plt.figure(figsize=(10, 6))
    product_df = merged_df[merged_df['product'] == product]
    plt.plot(product_df['date'], product_df['quantity_sold'], label='Actual Sales')
    plt.plot(product_df['date'], product_df['forecast_units'], label='Forecasted Sales')
    plt.title(f'Actual vs. Forecasted Sales for {product}')
    plt.xlabel('Date')
    plt.ylabel('Sales Units')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f'{product}_comparison.png'))
    plt.close()
