"""
Machine Learning Model Development (Member 3)

This module is responsible for:
- Preparing the feature matrix X and target vector y
- Splitting the data into train and test sets
- Training Linear Regression and Random Forest Regressor models
- Providing simple helper functions for prediction

The code is written in a simple style, with clear steps and comments.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Prepare feature matrix X and target vector y for regression models.

    We use:
    - Time based features created by Member 2 (month, day, weekday, hour, is_weekend)
    - Some basic electrical measurements

    Target:
    - Global_active_power

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed and feature engineered data.

    Returns
    -------
    X : numpy.ndarray
        Feature matrix.
    y : numpy.ndarray
        Target vector.
    feature_names : list of str
        Names of the features used (for reporting and feature importance plots).
    """
    feature_columns = [
        "month",
        "day",
        "weekday",
        "hour",
        "is_weekend",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]

    # Filter only columns that actually exist
    available_features = [col for col in feature_columns if col in df.columns]

    X = df[available_features].values  # feature matrix (2D)
    y = df["Global_active_power"].values  # target vector (1D)

    return X, y, available_features


def split_train_test(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and testing sets.

    Parameters
    ----------
    X : numpy.ndarray
        Feature matrix.
    y : numpy.ndarray
        Target vector.
    test_size : float
        Fraction of data used for testing.
    random_state : int
        Random state for reproducibility.

    Returns
    -------
    X_train, X_test, y_train, y_test : arrays
        Split data.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def train_linear_regression(X_train: np.ndarray, y_train: np.ndarray) -> LinearRegression:
    """
    Train a simple Linear Regression model.

    Parameters
    ----------
    X_train : numpy.ndarray
        Training feature matrix.
    y_train : numpy.ndarray
        Training target vector.

    Returns
    -------
    LinearRegression
        Trained model.
    """
    lin_reg = LinearRegression()
    lin_reg.fit(X_train, y_train)
    return lin_reg


def train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray, n_estimators: int = 100, random_state: int = 42
) -> RandomForestRegressor:
    """
    Train a Random Forest Regressor model (tree based ensemble).

    Parameters
    ----------
    X_train : numpy.ndarray
        Training feature matrix.
    y_train : numpy.ndarray
        Training target vector.
    n_estimators : int
        Number of trees.
    random_state : int
        Random state for reproducibility.

    Returns
    -------
    RandomForestRegressor
        Trained model.
    """
    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    rf.fit(X_train, y_train)
    return rf


def predict_models(
    lin_model: LinearRegression, rf_model: RandomForestRegressor, X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate predictions from both models.

    Parameters
    ----------
    lin_model : LinearRegression
        Trained linear regression model.
    rf_model : RandomForestRegressor
        Trained random forest model.
    X_test : numpy.ndarray
        Test feature matrix.

    Returns
    -------
    y_pred_lin : numpy.ndarray
        Predictions from linear regression.
    y_pred_rf : numpy.ndarray
        Predictions from random forest.
    """
    y_pred_lin = lin_model.predict(X_test)
    y_pred_rf = rf_model.predict(X_test)
    return y_pred_lin, y_pred_rf


if __name__ == "__main__":
    print("This module is used by main.py for model training and prediction.")

