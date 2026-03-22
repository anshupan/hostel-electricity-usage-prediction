"""
Data Mining & Feature Engineering (Member 2)

This module is responsible for:
- Creating simple time based features from the DateTime column
- Detecting peak usage days
- Doing monthly and daily trend analysis
- Basic outlier detection
- Demonstrating Data Structures & Algorithms (lists, dictionaries, sorting, searching)
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def engineer_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create simple features from the DateTime column.

    New features:
    - year, month, day, weekday (0=Monday), hour
    - is_weekend (0 or 1)

    Parameters
    ----------
    df : pd.DataFrame
        Input data with a 'DateTime' column.

    Returns
    -------
    pd.DataFrame
        DataFrame with added feature columns.
    """
    dt = df["DateTime"]
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["weekday"] = dt.dt.weekday
    df["hour"] = dt.dt.hour
    df["is_weekend"] = df["weekday"].apply(lambda x: 1 if x >= 5 else 0)
    return df


def aggregate_daily_usage(df: pd.DataFrame) -> Dict[str, float]:
    """
    Aggregate total daily global active power usage.

    We use a Python dictionary to show DSA usage where:
    - key: date string in 'YYYY-MM-DD' format
    - value: total usage for that day

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed data.

    Returns
    -------
    dict
        Mapping from date string to total daily usage.
    """
    daily_usage: Dict[str, float] = {}

    for _, row in df.iterrows():
        date_str = row["Date"].strftime("%Y-%m-%d")
        value = float(row["Global_active_power"])

        # Dictionary (hash map) usage
        if date_str not in daily_usage:
            daily_usage[date_str] = 0.0
        daily_usage[date_str] += value

    return daily_usage


def bubble_sort_usage(items: List[Tuple[str, float]], reverse: bool = True) -> List[Tuple[str, float]]:
    """
    Simple bubble sort implementation for educational purposes.

    Each item is a (date_str, usage_value) tuple.

    Parameters
    ----------
    items : list of tuple
        List of (date, usage) pairs.
    reverse : bool
        If True, sort in descending order of usage.

    Returns
    -------
    list of tuple
        Sorted list.
    """
    n = len(items)
    # Convert to a new list so that original is not modified
    sorted_items = items.copy()

    for i in range(n):
        for j in range(0, n - i - 1):
            if reverse:
                condition = sorted_items[j][1] < sorted_items[j + 1][1]
            else:
                condition = sorted_items[j][1] > sorted_items[j + 1][1]

            if condition:
                # Swap elements
                temp = sorted_items[j]
                sorted_items[j] = sorted_items[j + 1]
                sorted_items[j + 1] = temp

    return sorted_items


def linear_search_by_date(items: List[Tuple[str, float]], target_date: str) -> Tuple[str, float]:
    """
    Perform a simple linear search over (date, usage) pairs.

    Parameters
    ----------
    items : list of tuple
        List of (date, usage) items.
    target_date : str
        Date string to search for.

    Returns
    -------
    tuple
        Matching (date, usage) pair or (None, -1.0) if not found.
    """
    for date_str, usage in items:
        if date_str == target_date:
            return date_str, usage
    return None, -1.0


def detect_peak_usage(daily_usage: Dict[str, float], top_n: int = 5) -> List[Tuple[str, float]]:
    """
    Detect peak usage days using sorting.

    We:
    - Convert the dictionary to a list
    - Use bubble sort (DSA) to sort by usage
    - Take the top N records

    Parameters
    ----------
    daily_usage : dict
        Mapping of date to usage.
    top_n : int
        Number of top days to return.

    Returns
    -------
    list of tuple
        List of (date, usage) pairs sorted by highest usage.
    """
    items = list(daily_usage.items())
    sorted_items = bubble_sort_usage(items, reverse=True)
    return sorted_items[:top_n]


def detect_outlier_days(daily_usage: Dict[str, float], threshold: float = 2.5) -> List[Tuple[str, float]]:
    """
    Detect outlier days using a simple z-score method.

    Parameters
    ----------
    daily_usage : dict
        Mapping of date to usage.
    threshold : float
        Z-score threshold to mark an outlier.

    Returns
    -------
    list of tuple
        List of (date, usage) that are considered outliers.
    """
    dates = list(daily_usage.keys())
    values = np.array(list(daily_usage.values()), dtype=float)

    mean_val = float(values.mean())
    std_val = float(values.std()) if float(values.std()) > 0 else 1.0

    outliers: List[Tuple[str, float]] = []

    for i in range(len(values)):
        z_score = abs((values[i] - mean_val) / std_val)
        if z_score > threshold:
            outliers.append((dates[i], float(values[i])))

    return outliers


def compute_monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute simple monthly total usage trend.

    Parameters
    ----------
    df : pd.DataFrame
        Data with numeric 'Global_active_power' and 'month' columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: month, total_usage.
    """
    monthly = (
        df.groupby("month")["Global_active_power"]
        .sum()
        .reset_index()
        .rename(columns={"Global_active_power": "total_usage"})
    )
    return monthly


def compute_daily_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute simple daily total usage trend using pandas.

    This complements the dictionary based aggregation.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed data.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: date, total_usage.
    """
    daily = (
        df.groupby("Date")["Global_active_power"]
        .sum()
        .reset_index()
        .rename(columns={"Date": "date", "Global_active_power": "total_usage"})
    )
    return daily


def compute_peak_hour(df: pd.DataFrame) -> Tuple[int, float]:
    """
    Compute the hour of the day with highest average global active power.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed and feature engineered data (must contain 'hour').

    Returns
    -------
    tuple
        (peak_hour, peak_hour_avg_usage)
    """
    hourly = (
        df.groupby("hour")["Global_active_power"]
        .mean()
        .reset_index()
        .rename(columns={"Global_active_power": "avg_usage"})
    )

    # Find the row with maximum average usage
    idx_max = hourly["avg_usage"].idxmax()
    peak_row = hourly.loc[idx_max]
    peak_hour = int(peak_row["hour"])
    peak_hour_avg = float(peak_row["avg_usage"])
    return peak_hour, peak_hour_avg


if __name__ == "__main__":
    print("This module is intended to be used from main.py and not run directly.")

