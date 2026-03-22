"""
Data Collection & Preprocessing (Member 1)

This module is responsible for:
- Loading the UCI Household Electric Power Consumption dataset from CSV
- Converting date and time columns to a single datetime column
- Filtering only two months of data (for example, January and February 2007)
- Handling missing values

The code is intentionally kept simple so that MCA students can understand and modify it.
"""

import os
from typing import Tuple

import numpy as np
import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load the household power consumption dataset from a CSV file.

    In this project we assume a normal comma separated CSV file. If your
    copy of the UCI dataset still uses semicolons you can either convert
    it to comma separated form or change the separator in this function.

    The value '?' is treated as missing.

    Parameters
    ----------
    file_path : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw loaded data.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")

    # Use default pandas behaviour (comma separated) and treat '?' as NaN.
    df = pd.read_csv(file_path, na_values=["?"])
    return df


def create_datetime_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine Date and Time string columns into a single DateTime column.

    Parameters
    ----------
    df : pd.DataFrame
        Input data with 'Date' and 'Time' columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with new 'DateTime' column and a cleaned 'Date' column in datetime format.
    """
    # Our datasets use day-month-year and 12 hour time with AM/PM.
    # Example: 01-01-2007 and 12:00:00 AM
    df["DateTime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d-%m-%Y %I:%M:%S %p",
        errors="coerce",
    )
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
    return df


def filter_two_months(df: pd.DataFrame, year: int = 2007, months: Tuple[int, int] = (1, 2)) -> pd.DataFrame:
    """
    Filter the dataset to keep only the selected two months of a given year.

    By default we use January (1) and February (2) of 2007 as a simple example.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with a 'Date' column in datetime format.
    year : int
        Year to filter.
    months : tuple of int
        Two month numbers to keep (e.g. (1, 2)).

    Returns
    -------
    pd.DataFrame
        Filtered data with only the selected months.
    """
    month_list = list(months)
    mask = (df["Date"].dt.year == year) & (df["Date"].dt.month.isin(month_list))
    filtered = df.loc[mask].copy()
    return filtered


def convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert important measurement columns to numeric, handling missing values like '?'.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with numeric columns converted.
    """
    numeric_cols = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.

    We perform a simple strategy:
    - Drop rows where the target 'Global_active_power' is missing
    - For other numeric columns, fill missing values with the column mean

    This is not the only way but is easy to understand and implement.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame after numeric conversion.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    # Drop rows with missing target
    df = df.dropna(subset=["Global_active_power"])

    # Fill other numeric columns with mean (use .loc to avoid copy warnings)
    numeric_df = df.select_dtypes(include=[np.number])
    means = numeric_df.mean()
    df.loc[:, numeric_df.columns] = numeric_df.fillna(means)

    return df


def preprocess_data(file_path: str) -> Tuple[pd.DataFrame, float]:
    """
    Full preprocessing pipeline used by main.py.

    Steps:
    1. Load raw data from CSV
    2. Create datetime columns
    3. Filter two months of data
    4. Convert numeric columns
    5. Handle missing values

    Parameters
    ----------
    file_path : str
        Path to dataset file.

    Returns
    -------
    pd.DataFrame
        Cleaned and filtered data ready for data mining and machine learning.
    float
        Percentage of missing values in the raw dataset (before cleaning).
    """
    # Load raw data
    df = load_dataset(file_path)

    # Simple missing value percentage on the raw data
    total_cells = float(df.shape[0] * df.shape[1]) if df.shape[0] > 0 else 0.0
    if total_cells > 0:
        missing_count = float(df.isna().sum().sum())
        missing_percentage = (missing_count / total_cells) * 100.0
    else:
        missing_percentage = 0.0

    # Normal preprocessing steps
    df = create_datetime_column(df)
    df = filter_two_months(df)
    df = convert_numeric_columns(df)
    df = handle_missing_values(df)

    return df, missing_percentage


if __name__ == "__main__":
    # Simple manual test (can be used during development)
    default_path = os.path.join("data", "household_power_consumption.csv")
    if os.path.exists(default_path):
        processed, miss_pct = preprocess_data(default_path)
        print("Preprocessed data shape (rows, columns):", processed.shape)
        print("Approx. missing percentage in raw data:", round(miss_pct, 2), "%")
    else:
        print("Dataset not found. Please place the CSV file in the 'data' folder.")

