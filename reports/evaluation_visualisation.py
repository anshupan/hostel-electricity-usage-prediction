"""
Evaluation, Visualisation & Reporting (Member 4)

This module is responsible for:
- Calculating evaluation metrics (MAE, RMSE, R2 score)
- Creating visualisations for trends, predictions and feature importance
- Writing detailed subgrade-based evaluation reports
- Organising reports in a versioned folder structure by dataset and date

The graphs are saved as image files instead of being shown on screen.
"""

import os
from datetime import date
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_report_paths(dataset_path: str) -> Dict[str, str]:
    """
    Build a versioned report directory structure based on dataset name and current date.

    Structure:
    reports/
        dataset_name/
            YYYY-MM-DD/
                evaluation_report.txt
                mining_report.txt
                model_summary.txt
                graphs/

    Parameters
    ----------
    dataset_path : str
        Path to the dataset file.

    Returns
    -------
    dict
        Dictionary with important paths.
    """
    dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]
    today_str = date.today().strftime("%Y-%m-%d")

    base_dir = os.path.join("reports", dataset_name, today_str)
    graphs_dir = os.path.join(base_dir, "graphs")

    os.makedirs(graphs_dir, exist_ok=True)

    paths = {
        "dataset_name": dataset_name,
        "date": today_str,
        "base_dir": base_dir,
        "graphs_dir": graphs_dir,
        "evaluation_report": os.path.join(base_dir, "evaluation_report.txt"),
        "mining_report": os.path.join(base_dir, "mining_report.txt"),
        "model_summary": os.path.join(base_dir, "model_summary.txt"),
    }
    return paths


def evaluate_regression_models(
    y_test: np.ndarray, y_pred_lin: np.ndarray, y_pred_rf: np.ndarray
) -> Dict[str, float]:
    """
    Compute MAE, RMSE and R2 score for both models.

    Parameters
    ----------
    y_test : numpy.ndarray
        True target values.
    y_pred_lin : numpy.ndarray
        Predictions from Linear Regression.
    y_pred_rf : numpy.ndarray
        Predictions from Random Forest.

    Returns
    -------
    dict
        Dictionary containing the main metrics for both models.
    """
    metrics: Dict[str, float] = {}

    # Linear Regression metrics
    metrics["lin_mae"] = mean_absolute_error(y_test, y_pred_lin)
    lin_mse = mean_squared_error(y_test, y_pred_lin)
    metrics["lin_rmse"] = float(np.sqrt(lin_mse))
    metrics["lin_r2"] = r2_score(y_test, y_pred_lin)

    # Random Forest metrics
    metrics["rf_mae"] = mean_absolute_error(y_test, y_pred_rf)
    rf_mse = mean_squared_error(y_test, y_pred_rf)
    metrics["rf_rmse"] = float(np.sqrt(rf_mse))
    metrics["rf_r2"] = r2_score(y_test, y_pred_rf)

    return metrics


def plot_daily_trend(daily_trend: pd.DataFrame, graphs_dir: str, file_name: str = "daily_trend.png") -> str:
    """
    Plot daily total usage trend and save as an image inside the graphs folder.

    Parameters
    ----------
    daily_trend : pd.DataFrame
        DataFrame with columns: date, total_usage.
    graphs_dir : str
        Path to the graphs directory.
    file_name : str
        Name of the output file.

    Returns
    -------
    str
        Full path to the saved image.
    """
    path = os.path.join(graphs_dir, file_name)

    plt.figure(figsize=(10, 4))
    plt.plot(daily_trend["date"], daily_trend["total_usage"], marker="o", linestyle="-")
    plt.xlabel("Date")
    plt.ylabel("Total Global Active Power")
    plt.title("Daily Electricity Usage Trend")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    return path


def plot_monthly_trend(
    monthly_trend: pd.DataFrame, graphs_dir: str, file_name: str = "monthly_trend.png"
) -> str:
    """
    Plot monthly total usage trend and save as an image inside the graphs folder.

    Parameters
    ----------
    monthly_trend : pd.DataFrame
        DataFrame with columns: month, total_usage.
    graphs_dir : str
        Path to the graphs directory.
    file_name : str
        Name of the output file.

    Returns
    -------
    str
        Full path to the saved image.
    """
    path = os.path.join(graphs_dir, file_name)

    plt.figure(figsize=(6, 4))
    plt.bar(monthly_trend["month"].astype(str), monthly_trend["total_usage"])
    plt.xlabel("Month")
    plt.ylabel("Total Global Active Power")
    plt.title("Monthly Electricity Usage Trend")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    return path


def plot_actual_vs_predicted(
    y_test: np.ndarray,
    y_pred_lin: np.ndarray,
    y_pred_rf: np.ndarray,
    graphs_dir: str,
    file_name: str = "actual_vs_predicted.png",
) -> str:
    """
    Plot actual vs predicted values for both models in one graph.

    Parameters
    ----------
    y_test : numpy.ndarray
        True target values.
    y_pred_lin : numpy.ndarray
        Predictions from Linear Regression.
    y_pred_rf : numpy.ndarray
        Predictions from Random Forest.
    graphs_dir : str
        Path to graphs directory.
    file_name : str
        Output image name.

    Returns
    -------
    str
        Full path to the saved image.
    """
    path = os.path.join(graphs_dir, file_name)

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred_lin, alpha=0.4, label="Linear Regression", s=10)
    plt.scatter(y_test, y_pred_rf, alpha=0.4, label="Random Forest", s=10)
    min_val = float(min(y_test.min(), y_pred_lin.min(), y_pred_rf.min()))
    max_val = float(max(y_test.max(), y_pred_lin.max(), y_pred_rf.max()))
    plt.plot([min_val, max_val], [min_val, max_val], "k--", label="Ideal line")
    plt.xlabel("Actual Global Active Power")
    plt.ylabel("Predicted Global Active Power")
    plt.title("Actual vs Predicted Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    return path


def plot_feature_importance(
    feature_names: List[str],
    rf_importances: np.ndarray,
    graphs_dir: str,
    file_name: str = "feature_importance.png",
) -> str:
    """
    Plot feature importance for the Random Forest model.

    Parameters
    ----------
    feature_names : list of str
        Names of features used in the model.
    rf_importances : numpy.ndarray
        Feature importance values from the Random Forest model.
    graphs_dir : str
        Path to graphs directory.
    file_name : str
        Output image name.

    Returns
    -------
    str
        Full path to the saved image.
    """
    path = os.path.join(graphs_dir, file_name)

    plt.figure(figsize=(8, 4))
    indices = np.argsort(rf_importances)[::-1]
    sorted_names = [feature_names[i] for i in indices]
    sorted_values = rf_importances[indices]

    plt.bar(range(len(sorted_names)), sorted_values)
    plt.xticks(range(len(sorted_names)), sorted_names, rotation=45, ha="right")
    plt.ylabel("Importance")
    plt.title("Random Forest Feature Importance")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    return path


def write_subgrade_evaluation_report(
    evaluation_report_path: str,
    metrics: Dict[str, float],
    missing_percentage: float,
    num_outliers: int,
    highest_day: str,
    highest_day_usage: float,
    peak_hour: int,
    monthly_trend: pd.DataFrame,
    y_test: np.ndarray,
    y_pred_lin: np.ndarray,
    y_pred_rf: np.ndarray,
) -> str:
    """
    Write a detailed evaluation report organised into subgrades.

    Sections:
    A. Model Performance Subgrade
    B. Data Quality Subgrade
    C. Data Mining Subgrade
    D. Prediction Accuracy Subgrade
    """
    # Simple model ranking based on RMSE (lower is better)
    rmse_lin = metrics.get("lin_rmse", 0.0)
    rmse_rf = metrics.get("rf_rmse", 0.0)
    if rmse_lin < rmse_rf:
        ranking_text = "1) Linear Regression (lower RMSE)\n2) Random Forest"
    else:
        ranking_text = "1) Random Forest (lower RMSE)\n2) Linear Regression"

    # Monthly trend summary (which month had highest usage)
    month_idx = monthly_trend["total_usage"].idxmax()
    best_month_row = monthly_trend.loc[month_idx]
    best_month = int(best_month_row["month"])
    best_month_usage = float(best_month_row["total_usage"])

    # Basic error distribution explanation for Random Forest (usually the better model)
    errors_rf = y_test - y_pred_rf
    abs_errors_rf = np.abs(errors_rf)
    mean_abs_error = float(abs_errors_rf.mean())
    max_abs_error = float(abs_errors_rf.max())

    with open(evaluation_report_path, "w", encoding="utf-8") as f:
        f.write("Hostel Electricity Usage Analysis & Prediction System\n")
        f.write("Detailed Evaluation Report (Subgrade Based)\n")
        f.write("=====================================================\n\n")

        # A. Model Performance Subgrade
        f.write("A. Model Performance Subgrade\n")
        f.write("--------------------------------\n")
        f.write(f"Linear Regression - MAE : {metrics['lin_mae']:.4f}\n")
        f.write(f"Linear Regression - RMSE: {metrics['lin_rmse']:.4f}\n")
        f.write(f"Linear Regression - R2  : {metrics['lin_r2']:.4f}\n\n")
        f.write(f"Random Forest   - MAE : {metrics['rf_mae']:.4f}\n")
        f.write(f"Random Forest   - RMSE: {metrics['rf_rmse']:.4f}\n")
        f.write(f"Random Forest   - R2  : {metrics['rf_r2']:.4f}\n\n")
        f.write("Model comparison ranking (based on RMSE):\n")
        f.write(ranking_text + "\n\n")

        # B. Data Quality Subgrade
        f.write("B. Data Quality Subgrade\n")
        f.write("-------------------------\n")
        f.write(f"Approximate missing value percentage in raw data: {missing_percentage:.2f}%\n")
        f.write(f"Number of detected outlier days (based on z-score): {num_outliers}\n")
        f.write(
            "Data consistency: After preprocessing, missing values are handled using\n"
            "simple mean imputation for numeric fields and rows with missing target\n"
            "values are dropped. This gives a reasonably clean dataset for modelling.\n\n"
        )

        # C. Data Mining Subgrade
        f.write("C. Data Mining Subgrade\n")
        f.write("------------------------\n")
        f.write(f"Highest consumption day: {highest_day}  (total usage ≈ {highest_day_usage:.3f})\n")
        f.write(f"Peak usage hour of the day: {peak_hour}:00 (highest average load over all days)\n")
        f.write(
            f"Month with highest total usage: {best_month}  "
            f"(total usage ≈ {best_month_usage:.3f})\n"
        )
        f.write(
            "Overall, the monthly trend shows how consumption is distributed across\n"
            "the selected two months and helps to identify heavier usage periods.\n\n"
        )

        # D. Prediction Accuracy Subgrade
        f.write("D. Prediction Accuracy Subgrade\n")
        f.write("--------------------------------\n")
        f.write(
            "The models are evaluated on a separate test set that was not used during\n"
            "training. The Random Forest model generally achieves lower error than\n"
            "the Linear Regression model.\n\n"
        )
        f.write(
            f"For the Random Forest model, the average absolute error is about "
            f"{mean_abs_error:.4f}, while the largest observed absolute error on\n"
            f"the test set is about {max_abs_error:.4f}.\n"
        )
        f.write(
            "Most prediction errors are small compared to the scale of the target,\n"
            "which means the model is able to follow the overall pattern of the\n"
            "electricity usage. The Actual vs Predicted graph stored in the graphs\n"
            "folder visually confirms this behaviour.\n"
        )

    return evaluation_report_path


def write_mining_report(
    mining_report_path: str,
    peak_days: List[tuple],
    outliers: List[tuple],
    peak_hour: int,
    peak_hour_avg: float,
    monthly_trend: pd.DataFrame,
) -> str:
    """
    Write a separate mining report with more detailed pattern information.
    """
    with open(mining_report_path, "w", encoding="utf-8") as f:
        f.write("Hostel Electricity Usage Analysis & Prediction System\n")
        f.write("Data Mining Report\n")
        f.write("====================\n\n")

        f.write("Peak usage days (sorted by total usage):\n")
        for date_str, usage in peak_days:
            f.write(f"- {date_str}: {usage:.3f}\n")
        f.write("\n")

        f.write(f"Peak hour (highest average load over all days): {peak_hour}:00\n")
        f.write(f"Average usage during peak hour: {peak_hour_avg:.3f}\n\n")

        f.write("Monthly usage summary (month, total_usage):\n")
        for _, row in monthly_trend.iterrows():
            f.write(f"- Month {int(row['month'])}: {float(row['total_usage']):.3f}\n")
        f.write("\n")

        f.write("Outlier days detected (date, total_usage):\n")
        if not outliers:
            f.write("- No strong outliers detected based on the chosen threshold.\n")
        else:
            for date_str, usage in outliers:
                f.write(f"- {date_str}: {usage:.3f}\n")

    return mining_report_path


def write_model_summary(
    model_summary_path: str,
    dataset_name: str,
    data_shape: tuple,
    feature_names: List[str],
    train_size: int,
    test_size: int,
) -> str:
    """
    Write a simple model summary report.
    """
    rows, cols = data_shape

    with open(model_summary_path, "w", encoding="utf-8") as f:
        f.write("Hostel Electricity Usage Analysis & Prediction System\n")
        f.write("Model Summary Report\n")
        f.write("======================\n\n")

        f.write(f"Dataset name          : {dataset_name}\n")
        f.write(f"Number of records     : {rows}\n")
        f.write(f"Number of columns     : {cols}\n")
        f.write(f"Training set size     : {train_size}\n")
        f.write(f"Test set size         : {test_size}\n\n")

        f.write("Features used for modelling:\n")
        for name in feature_names:
            f.write(f"- {name}\n")

        f.write(
            "\nModels built:\n"
            "- Linear Regression (baseline linear model)\n"
            "- Random Forest Regressor (tree based ensemble model)\n"
        )

    return model_summary_path


if __name__ == "__main__":
    print("This module is used by main.py for evaluation and visualisation.")

