"""
Hostel Electricity Usage Analysis & Prediction System

This main script connects the work of all four team members:
- Member 1: Data collection and preprocessing
- Member 2: Data mining and feature engineering
- Member 3: Machine learning model development
- Member 4: Evaluation, visualisation and reporting

Execution is kept simple: running this file will:
- Show a list of dataset files present in the `data` folder
- Ask the user to choose one option by serial number
- Process the selected dataset and print the main results to the console.
"""

import os
from datetime import datetime

from src import data_preprocessing as m1
from src import data_mining_feature_engineering as m2
from models import model_training as m3
from reports import evaluation_visualisation as m4


def choose_dataset_from_data_folder(data_folder: str = "data") -> str:
    """
    List all dataset files present in the data folder and ask the user
    to select one by entering a serial number.

    Parameters
    ----------
    data_folder : str
        Path to the folder that contains dataset files.

    Returns
    -------
    str
        Full path to the selected dataset file, or an empty string if
        no dataset is available.
    """
    if not os.path.exists(data_folder):
        print(f"Data folder '{data_folder}' does not exist. Please create it and add datasets.")
        return ""

    files = []
    for name in os.listdir(data_folder):
        full_path = os.path.join(data_folder, name)
        # Consider only normal CSV files and ignore temporary lock files
        if (
            os.path.isfile(full_path)
            and name.lower().endswith(".csv")
            and not name.startswith(".~lock")
        ):
            files.append(name)

    if not files:
        print(f"No dataset files found in '{data_folder}'. Please add at least one CSV file (with .csv extension).")
        return ""

    # Sort file names alphabetically for stable ordering
    files.sort()

    print("=== Hostel Electricity Usage Analysis & Prediction System ===")
    print("Available datasets in 'data' folder:")

    for idx, fname in enumerate(files, start=1):
        full_path = os.path.join(data_folder, fname)
        modified_time = datetime.fromtimestamp(os.path.getmtime(full_path))
        time_str = modified_time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"{idx}. {fname} (modified: {time_str})")

    # Ask user to choose a dataset by serial number
    while True:
        choice = input(f"Enter option number (1-{len(files)}): ").strip()
        try:
            option = int(choice)
            if 1 <= option <= len(files):
                selected_file = os.path.join(data_folder, files[option - 1])
                print(f"\nYou selected: {files[option - 1]}")
                return selected_file
            else:
                print("Invalid option number. Please try again.")
        except ValueError:
            print("Please enter a valid integer option.")


def show_text_file(path: str, title: str) -> None:
    """
    Print the contents of a text file in a simple way.

    Parameters
    ----------
    path : str
        File path to read.
    title : str
        Small heading to show before the content.
    """
    print("\n==========================================")
    print(title)
    print("==========================================")
    if not os.path.exists(path):
        print("File not found:", path)
        return

    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                print(line.rstrip())
    except OSError as e:
        print("Could not read file:", path)
        print("Error:", e)


def main():
    """
    Main function to run the full pipeline.

    Steps:
    1. Show list of datasets in the data folder and let user choose one
    2. Load and preprocess data (Member 1)
    3. Perform data mining and feature engineering (Member 2)
    4. Train Linear Regression and Random Forest models (Member 3)
    5. Evaluate models and create detailed reports/plots (Member 4)
    """
    # 1. Select dataset from data folder
    dataset_path = choose_dataset_from_data_folder("data")
    if not dataset_path:
        return

    # 2. Member 1 - Preprocess data
    print("\n[Member 1] Loading and preprocessing data...")
    try:
        df, missing_pct = m1.preprocess_data(dataset_path)
    except FileNotFoundError as e:
        print(str(e))
        return

    print("Data after preprocessing:", df.shape[0], "rows,", df.shape[1], "columns")

    # 3. Member 2 - Data mining & feature engineering
    print("\n[Member 2] Performing feature engineering and data mining...")
    df = m2.engineer_time_features(df)

    daily_usage_dict = m2.aggregate_daily_usage(df)
    peak_days = m2.detect_peak_usage(daily_usage_dict, top_n=5)
    outliers = m2.detect_outlier_days(daily_usage_dict, threshold=2.5)
    daily_trend = m2.compute_daily_trend(df)
    monthly_trend = m2.compute_monthly_trend(df)
    peak_hour, peak_hour_avg = m2.compute_peak_hour(df)

    print("Top 5 peak usage days (date, total usage):")
    for date_str, usage in peak_days:
        print("  ", date_str, "->", round(usage, 3))

    print("\nNumber of detected outlier days:", len(outliers))

    # Demonstrate searching with simple linear search on daily usage
    if peak_days:
        search_date = peak_days[0][0]
        found_date, found_usage = m2.linear_search_by_date(list(daily_usage_dict.items()), search_date)
        print(
            f"\nSearching for highest peak day {search_date} in daily usage list ->",
            f"Found usage: {round(found_usage, 3)}",
        )

    # 4. Member 3 - Machine learning models
    print("\n[Member 3] Preparing data for machine learning models...")
    X, y, feature_names = m3.prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = m3.split_train_test(X, y, test_size=0.2, random_state=42)

    print("Training Linear Regression...")
    lin_model = m3.train_linear_regression(X_train, y_train)

    print("Training Random Forest Regressor (tree-based model)...")
    rf_model = m3.train_random_forest(X_train, y_train, n_estimators=100, random_state=42)

    y_pred_lin, y_pred_rf = m3.predict_models(lin_model, rf_model, X_test)

    # 5. Member 4 - Evaluation and reporting
    print("\n[Member 4] Evaluating models and generating reports...")

    # Build dynamic report folders based on dataset and date
    paths = m4.get_report_paths(dataset_path)

    # Evaluation metrics
    metrics = m4.evaluate_regression_models(y_test, y_pred_lin, y_pred_rf)

    # Subgrade evaluation report
    highest_day, highest_usage = peak_days[0] if peak_days else ("N/A", 0.0)
    evaluation_report_path = m4.write_subgrade_evaluation_report(
        paths["evaluation_report"],
        metrics,
        missing_pct,
        len(outliers),
        highest_day,
        float(highest_usage),
        peak_hour,
        monthly_trend,
        y_test,
        y_pred_lin,
        y_pred_rf,
    )

    # Separate mining report
    mining_report_path = m4.write_mining_report(
        paths["mining_report"],
        peak_days,
        outliers,
        peak_hour,
        peak_hour_avg,
        monthly_trend,
    )

    # Model summary report
    model_summary_path = m4.write_model_summary(
        paths["model_summary"],
        paths["dataset_name"],
        df.shape,
        feature_names,
        len(X_train),
        len(X_test),
    )

    # Graphs (stored inside dataset/date/graphs/)
    daily_plot_path = m4.plot_daily_trend(daily_trend, paths["graphs_dir"])
    monthly_plot_path = m4.plot_monthly_trend(monthly_trend, paths["graphs_dir"])
    actual_vs_pred_path = m4.plot_actual_vs_predicted(
        y_test, y_pred_lin, y_pred_rf, paths["graphs_dir"]
    )
    feature_imp_path = m4.plot_feature_importance(
        feature_names, rf_model.feature_importances_, paths["graphs_dir"]
    )

    print("\n=== Evaluation Metrics (Quick View) ===")
    print("Linear Regression -> MAE:", round(metrics["lin_mae"], 4))
    print("Linear Regression -> RMSE:", round(metrics["lin_rmse"], 4))
    print("Linear Regression -> R2:", round(metrics["lin_r2"], 4))
    print("Random Forest   -> MAE:", round(metrics["rf_mae"], 4))
    print("Random Forest   -> RMSE:", round(metrics["rf_rmse"], 4))
    print("Random Forest   -> R2:", round(metrics["rf_r2"], 4))

    print("\nReports and graphs saved under:", paths["base_dir"])

    # Simple CLI menu to let user view reports
    while True:
        print("\nWhat would you like to view?")
        print("1. Show evaluation report (subgrades)")
        print("2. Show data mining report")
        print("3. Show model summary")
        print("4. Show list of graph files")
        print("5. Exit")

        choice = input("Enter option (1-5): ").strip()

        if choice == "1":
            show_text_file(evaluation_report_path, "Evaluation Report (Subgrades)")
        elif choice == "2":
            show_text_file(mining_report_path, "Data Mining Report")
        elif choice == "3":
            show_text_file(model_summary_path, "Model Summary Report")
        elif choice == "4":
            print("\nGraphs generated (you can open these image files manually):")
            print(" -", daily_plot_path)
            print(" -", monthly_plot_path)
            print(" -", actual_vs_pred_path)
            print(" -", feature_imp_path)
        elif choice == "5":
            print("\nExiting program. Goodbye.")
            break
        else:
            print("Invalid option. Please enter a number between 1 and 5.")


if __name__ == "__main__":
    main()

