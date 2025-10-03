"""
Tool: demand_forecast_report

Purpose:
- Read historical sales data from CSV/XLSX.
- Perform EDA and trend analysis per product.
- Optionally ingest competitor price data and compute price gaps and correlations.
- Produce daily, weekly, or monthly demand forecasts (seasonal-naive) and a Markdown report with optional plots.

Inputs:
- sales_file (str): Path to sales CSV/XLSX file.
- Optional mapping overrides for column names (date_col, product_col, quantity_col, price_col, category_col, region_col, festival_col).
- regions (Optional[List[str]]): List of regions to filter by.
- categories (Optional[List[str]]): List of categories to filter by.
- competitor_file (Optional[str]): Path to competitor price CSV/XLSX file.
- Optional mapping overrides for competitor columns (competitor_date_col, competitor_product_col, competitor_price_col, competitor_brand_col).
- output_dir (Optional[str]): Directory to write the report and artifacts. Defaults to ./reports/demand_forecast_<timestamp>.
- forecast_horizon (int): Horizon in periods (days, weeks, months). Default 30.
- forecast_frequency (str): 'daily', 'weekly', or 'monthly'. Default 'daily'.
- top_n_products (int): Limit analysis and plots to top N products by total units. Default 5.

Outputs:
- Markdown report path
- CSV path for forecasts
- Plots directory (if matplotlib available)

Notes:
- Forecasts use seasonal naive method (repeat last season), falling back to naive last value when insufficient history.
- This avoids heavy dependencies while providing reasonable baseline forecasts.
"""
from __future__ import annotations

import os
import math
import datetime as dt
from typing import Optional, Dict, List

import pandas as pd
import numpy as np
from prophet import Prophet

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False


# ------------- Helpers -------------

def _abs(path: str) -> str:
    return os.path.abspath(path)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _read_table(path: str, sheet_name: Optional[str] = None, max_rows: Optional[int] = None) -> pd.DataFrame:
    path = _abs(path)
    _, ext = os.path.splitext(path)
    ext = ext.lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path, sheet_name=sheet_name, nrows=max_rows)
    elif ext == ".csv":
        # Try common encodings; fall back to default
        for enc in ["utf-8", "utf-8-sig", "latin-1"]:
            try:
                return pd.read_csv(path, encoding=enc, nrows=max_rows)
            except Exception:
                continue
        return pd.read_csv(path, nrows=max_rows)  # final attempt
    else:
        # Attempt CSV first, then Excel
        try:
            return pd.read_csv(path, nrows=max_rows)
        except Exception:
            return pd.read_excel(path, sheet_name=sheet_name, nrows=max_rows)


def _infer_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    cols_l = [c.lower() for c in columns]
    for cand in candidates:
        if cand.lower() in cols_l:
            return columns[cols_l.index(cand.lower())]
    # fuzzy contains
    for i, c in enumerate(cols_l):
        for cand in candidates:
            if cand.lower() in c:
                return columns[i]
    return None


def _seasonal_naive_forecast(series: pd.Series, horizon: int, season_length: int, freq: str) -> pd.Series:
    if series.empty:
        idx = pd.date_range(start=pd.Timestamp.today().normalize(), periods=horizon, freq=freq)
        return pd.Series([0.0] * horizon, index=idx)

    # Ensure monotonic index
    series = series.sort_index()

    if len(series) >= season_length:
        last_season = series.iloc[-season_length:]
        reps = int(math.ceil(horizon / season_length))
        values = np.tile(last_season.values, reps)[:horizon]
    else:
        last_val = float(series.iloc[-1])
        values = np.array([last_val] * horizon)

    # Next horizon dates
    last_idx = series.index[-1]
    # Shift one step ahead of last index
    start = (last_idx + pd.tseries.frequencies.to_offset(freq)) if freq else last_idx
    idx = pd.date_range(start=start, periods=horizon, freq=freq)
    return pd.Series(values, index=idx)

def _prophet_forecast(series: pd.Series, horizon: int, freq: str) -> pd.Series:
    if series.empty:
        idx = pd.date_range(start=pd.Timestamp.today().normalize(), periods=horizon, freq=freq)
        return pd.Series([0.0] * horizon, index=idx)

    # Prophet requires a specific format: ds and y columns
    df = series.reset_index()
    df.columns = ['ds', 'y']

    # Initialize and fit the model
    model = Prophet()
    model.fit(df)

    # Create future dataframe
    future = model.make_future_dataframe(periods=horizon, freq=freq)
    
    # Get forecast
    forecast = model.predict(future)
    
    # Extract the forecast values
    forecast_values = forecast['yhat'].iloc[-horizon:]
    
    # Get the corresponding dates
    forecast_dates = forecast['ds'].iloc[-horizon:]
    
    return pd.Series(forecast_values.values, index=forecast_dates)


def _linear_trend_slope(series: pd.Series) -> float:
    """Return slope per period using simple linear regression on index order."""
    if len(series) < 2:
        return 0.0
    y = series.values.astype(float)
    x = np.arange(len(y))
    # slope from polyfit degree 1
    try:
        slope = float(np.polyfit(x, y, 1)[0])
    except Exception:
        slope = 0.0
    return slope


def _safe_to_float(s):
    try:
        return float(s)
    except Exception:
        return np.nan


# ------------- Main Tool -------------

def demand_forecast_report(
    sales_file: str,
    date_col: Optional[str] = None,
    product_col: Optional[str] = None,
    quantity_col: Optional[str] = None,
    price_col: Optional[str] = None,
    category_col: Optional[str] = None,
    region_col: Optional[str] = None,
    festival_col: Optional[str] = None,
    regions: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    competitor_file: Optional[str] = None,
    competitor_date_col: Optional[str] = None,
    competitor_product_col: Optional[str] = None,
    competitor_price_col: Optional[str] = None,
    competitor_brand_col: Optional[str] = None,
    output_dir: Optional[str] = None,
    forecast_horizon: int = 30,
    forecast_frequency: str = 'daily',
    top_n_products: int = 5,
    max_rows: Optional[int] = None,
    recent_data_rows: Optional[int] = None,
) -> Dict:
    """
    Execute EDA, trends, optional competitor comparison, and generate daily, weekly, or monthly baseline forecasts.
    Returns a dict with success flag and artifact paths.
    """
    try:
        sales_df = _read_table(sales_file, max_rows=max_rows)
        if recent_data_rows and recent_data_rows > 0:
            sales_df = sales_df.tail(recent_data_rows)
        if sales_df is None or sales_df.empty:
            return {"success": False, "error": "Sales file is empty or unreadable."}

        # Infer columns if not provided
        if date_col is None:
            date_col = _infer_column(list(sales_df.columns), [
                "date", "order_date", "invoice_date", "timestamp", "datetime", "day"
            ])
        if product_col is None:
            product_col = _infer_column(list(sales_df.columns), [
                "product_id", "product", "sku", "item_id", "item", "product_code"
            ])
        if quantity_col is None:
            quantity_col = _infer_column(list(sales_df.columns), [
                "quantity", "qty", "units", "sold_units", "sales_units", "volume", "demand"
            ])
        if price_col is None:
            price_col = _infer_column(list(sales_df.columns), [
                "price", "unit_price", "sales_price", "selling_price"
            ])
        if category_col is None:
            category_col = _infer_column(list(sales_df.columns), ["category", "product_category"])
        if region_col is None:
            region_col = _infer_column(list(sales_df.columns), ["region", "city", "location"])
        if festival_col is None:
            festival_col = _infer_column(list(sales_df.columns), ["festival", "holiday"])

        missing = [name for name, col in {
            "date_col": date_col, "product_col": product_col, "quantity_col": quantity_col
        }.items() if col is None]
        if missing:
            return {"success": False, "error": f"Missing required columns: {', '.join(missing)}. Please provide the file with all the required columns for analysis, or provide the column mappings explicitly."}

        # Clean sales
        sales_df = sales_df.copy()
        sales_df[date_col] = pd.to_datetime(sales_df[date_col], errors='coerce')
        sales_df = sales_df.dropna(subset=[date_col, product_col, quantity_col])
        sales_df[quantity_col] = pd.to_numeric(sales_df[quantity_col], errors='coerce')
        if price_col and price_col in sales_df.columns:
            sales_df[price_col] = pd.to_numeric(sales_df[price_col], errors='coerce')
        sales_df = sales_df.dropna(subset=[quantity_col])
        sales_df = sales_df[sales_df[quantity_col] >= 0]

        # Filter by regions and categories
        if regions and region_col and region_col in sales_df.columns:
            sales_df = sales_df[sales_df[region_col].isin(regions)]
        if categories and category_col and category_col in sales_df.columns:
            sales_df = sales_df[sales_df[category_col].isin(categories)]

        if sales_df.empty:
            return {"success": False, "error": "Sales data is empty after cleaning and filtering."}

        sales_df = sales_df.sort_values(by=[product_col, date_col])

        # EDA summary
        num_rows = int(len(sales_df))
        num_products = int(sales_df[product_col].nunique())
        date_min = pd.to_datetime(sales_df[date_col]).min()
        date_max = pd.to_datetime(sales_df[date_col]).max()
        missing_counts = sales_df.isna().sum().to_dict()

        group_by_cols_eda = [product_col]
        if region_col and region_col in sales_df.columns:
            group_by_cols_eda.append(region_col)

        total_by_product = sales_df.groupby(group_by_cols_eda)[quantity_col].sum().sort_values(ascending=False)
        top_products_data = total_by_product.head(max(1, top_n_products))
        top_products = list(top_products_data.index)
        top_df = top_products_data.reset_index()
        top_df.columns = group_by_cols_eda + ["total_units"]
        if total_by_product.sum() > 0:
            top_df["share_pct"] = (top_df["total_units"] / float(total_by_product.sum()) * 100).round(2)
        else:
            top_df["share_pct"] = 0.0

        # Set frequency and season length
        if forecast_frequency == 'daily':
            freq_code = 'D'
            season_len = 7
        elif forecast_frequency == 'weekly':
            freq_code = 'W'
            season_len = 52
        elif forecast_frequency == 'monthly':
            freq_code = 'M'
            season_len = 12
        else:
            return {"success": False, "error": f"Invalid forecast_frequency: {forecast_frequency}. Must be 'daily', 'weekly', or 'monthly'."}

        # Resample helper
        def aggregate_sales_by_freq(df: pd.DataFrame, freq: str) -> pd.DataFrame:
            # Sum quantity per period per product
            group_by_cols = [product_col]
            if region_col and region_col in df.columns:
                group_by_cols.append(region_col)
            
            out = (
                df.set_index(date_col)
                  .groupby(group_by_cols)[quantity_col]
                  .resample(freq).sum()
                  .reset_index()
            )
            return out

        agg_sales = aggregate_sales_by_freq(sales_df, freq_code)

        # Festival feature
        if festival_col and festival_col in sales_df.columns:
            sales_df[festival_col] = sales_df[festival_col].fillna(0).apply(lambda x: 1 if x != 0 else 0)
            festival_dates = sales_df[sales_df[festival_col] == 1][date_col].unique()
        else:
            festival_dates = []

        # Forecasts per top product
        def make_forecasts_per_freq(sales_agg: pd.DataFrame, freq: str, horizon: int, region_col: Optional[str] = None) -> pd.DataFrame:
            rows = []
            group_by_cols = [product_col]
            if region_col and region_col in sales_agg.columns:
                group_by_cols.append(region_col)
            
            for group, series_data in sales_agg.groupby(group_by_cols):
                s = (
                    series_data
                    .set_index(date_col)[quantity_col]
                    .asfreq(freq, fill_value=0.0)
                    .sort_index()
                )
                fc = _prophet_forecast(s, horizon=horizon, freq=freq)
                for ts, val in fc.items():
                    row = {date_col: ts, "forecast_units": float(val)}
                    if region_col and region_col in sales_agg.columns:
                        row[product_col] = group[0]
                        row[region_col] = group[1]
                    else:
                        row[product_col] = group
                    rows.append(row)
            return pd.DataFrame(rows)

        forecast = make_forecasts_per_freq(agg_sales, freq_code, forecast_horizon, region_col=region_col)

        # Prepare output directories
        ts_str = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        base_out = _abs(output_dir) if output_dir else _abs(os.path.join("reports", f"demand_forecast_{ts_str}"))
        _ensure_dir(base_out)
        plots_dir = os.path.join(base_out, "plots")
        _ensure_dir(plots_dir)

        # Save forecasts
        forecast_csv = os.path.join(base_out, f"{forecast_frequency}_forecast.csv")
        forecast.to_csv(forecast_csv, index=False)

        # Generate plots for top products
        if HAS_MPL:
            group_by_cols = [product_col]
            if region_col and region_col in agg_sales.columns:
                group_by_cols.append(region_col)
            
            for group, series_data in agg_sales.groupby(group_by_cols):
                prod = group[0] if isinstance(group, tuple) else group
                region = group[1] if isinstance(group, tuple) and len(group) > 1 else None
                
                ds = (
                    series_data
                    .set_index(date_col)[quantity_col]
                    .asfreq(freq_code, fill_value=0.0)
                    .sort_index()
                )
                
                dfc_query = f'{product_col} == "{prod}"'
                if region:
                    dfc_query += f' and {region_col} == "{region}"'
                
                dfc = (
                    forecast.query(dfc_query)
                    .set_index(date_col)["forecast_units"]
                    .sort_index()
                )
                
                fig, ax = plt.subplots(figsize=(12, 5))
                ds.plot(ax=ax, label=f"Actual {forecast_frequency.capitalize()} Units")
                dfc.plot(ax=ax, style="--", label="Forecast")
                
                title = f"{forecast_frequency.capitalize()} Demand Forecast - {prod}"
                if region:
                    title += f" ({region})"
                
                ax.set_title(title)
                ax.set_xlabel("Date")
                ax.set_ylabel("Units")
                ax.legend()
                fig.tight_layout()
                
                plot_filename = f"{str(prod).replace('/', '_')}"
                if region:
                    plot_filename += f"_{str(region).replace('/', '_')}"
                plot_filename += f"_{forecast_frequency}.png"
                
                fig.savefig(os.path.join(plots_dir, plot_filename))
                plt.close(fig)

        # Build Markdown report
        report_md = os.path.join(base_out, "report.md")
        with open(report_md, "w", encoding="utf-8") as f:
            f.write(f"# {forecast_frequency.capitalize()} Demand Forecast Report\n\n")
            f.write(f"Generated: {dt.datetime.now().isoformat()} \n\n")
            f.write("## Dataset Overview\n")
            f.write(f"- Rows (cleaned): {num_rows}\n")
            f.write(f"- Products: {num_products}\n")
            f.write(f"- Date Range: {date_min.date()} to {date_max.date()}\n\n")

            f.write("### Top Products by Units\n\n")
            try:
                f.write(top_df.to_markdown(index=False))
            except Exception:
                f.write(top_df.to_string(index=False))
            f.write("\n\n")

            f.write("## Forecast Summary\n\n")
            f.write(f"- Forecast frequency: {forecast_frequency}\n")
            f.write(f"- Forecast horizon: {forecast_horizon} periods\n\n")
            f.write(f"- Forecast CSV: `{forecast_csv}`\n")
            if HAS_MPL:
                f.write(f"- Plots directory: `{plots_dir}`\n")

        content = {
            "report_path": _abs(report_md),
            "forecast_csv": _abs(forecast_csv),
            "plots_dir": _abs(plots_dir) if HAS_MPL else None,
            "top_products": list(top_products_data.index) if not isinstance(top_products_data.index, pd.MultiIndex) else [idx[0] for idx in top_products_data.index],
            "date_range": [str(date_min.date()), str(date_max.date())],
        }
        return {"success": True, "content": content}

    except Exception as e:
        return {"success": False, "error": f"Failed to generate forecast report: {e}"}

def get_data_insights(
    sales_file: str,
    recent_data_rows: int,
    top_n_products: int = 5,
) -> Dict:
    """
    Reads recent sales data, performs EDA, and returns insights for an LLM to forecast.
    """
    try:
        # 1. Read recent data
        sales_df = _read_table(sales_file)
        if recent_data_rows and recent_data_rows > 0:
            sales_df = sales_df.tail(recent_data_rows)

        if sales_df is None or sales_df.empty:
            return {"success": False, "error": "Sales file is empty or unreadable."}

        # 2. Infer columns and clean data
        date_col = _infer_column(list(sales_df.columns), ["date", "order_date", "invoice_date", "timestamp", "datetime", "day"])
        product_col = _infer_column(list(sales_df.columns), ["product_id", "product", "sku", "item_id", "item", "product_code"])
        quantity_col = _infer_column(list(sales_df.columns), ["quantity", "qty", "units", "sold_units", "sales_units", "volume", "demand"])

        missing = [name for name, col in {"date_col": date_col, "product_col": product_col, "quantity_col": quantity_col}.items() if col is None]
        if missing:
            return {"success": False, "error": f"Missing required columns: {', '.join(missing)}."}

        sales_df = sales_df.copy()
        sales_df[date_col] = pd.to_datetime(sales_df[date_col], errors='coerce')
        sales_df = sales_df.dropna(subset=[date_col, product_col, quantity_col])
        sales_df[quantity_col] = pd.to_numeric(sales_df[quantity_col], errors='coerce')
        sales_df = sales_df.dropna(subset=[quantity_col])
        sales_df = sales_df[sales_df[quantity_col] >= 0]

        if sales_df.empty:
            return {"success": False, "error": "Sales data is empty after cleaning and filtering."}

        # Aggregate sales by product and day to avoid duplicate timestamps
        sales_df = sales_df.groupby([date_col, product_col])[quantity_col].sum().reset_index()
        sales_df = sales_df.sort_values(by=[product_col, date_col])

        # 3. EDA summary
        num_rows = int(len(sales_df))
        num_products = int(sales_df[product_col].nunique())
        date_min = pd.to_datetime(sales_df[date_col]).min()
        date_max = pd.to_datetime(sales_df[date_col]).max()

        total_by_product = sales_df.groupby(product_col)[quantity_col].sum().sort_values(ascending=False)
        top_products_data = total_by_product.head(max(1, top_n_products))
        top_products = list(top_products_data.index)

        # 4. Generate insights for each top product
        insights = {}
        for product in top_products:
            product_sales = sales_df[sales_df[product_col] == product]
            ts = product_sales.set_index(date_col)[quantity_col].asfreq('D', fill_value=0.0).sort_index()
            
            trend = _linear_trend_slope(ts)
            mean_sales = float(ts.mean())
            std_sales = float(ts.std())

            insights[product] = {
                "trend_slope": trend,
                "mean_daily_sales": mean_sales,
                "std_daily_sales": std_sales,
                "total_sales": int(product_sales[quantity_col].sum()),
                "data_points": len(ts),
            }

        # 5. Format the output for the LLM
        output = {
            "data_summary": {
                "num_rows": num_rows,
                "num_products": num_products,
                "date_range": [str(date_min.date()), str(date_max.date())],
            },
            "top_products_insights": insights,
        }

        return {"success": True, "content": output}

    except Exception as e:
        return {"success": False, "error": str(e)}