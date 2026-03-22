Hostel Electricity Usage Analysis & Prediction System
=====================================================

This is an major project titled **"Hostel Electricity Usage Analysis & Prediction System"**.
The project uses the UCI Household Electric Power Consumption dataset to analyse and predict electricity
usage for a hostel-like environment using two months of data.

The project is intentionally written in simple and clear Python, suitable for university submission.

Folder Structure
----------------

- **data/**  
  Raw dataset files. Please place the UCI dataset here.

- **src/**  
  Source code for data collection, preprocessing, data mining and feature engineering.

- **models/**  
  Source code for machine learning model training and prediction. Trained model files can also be stored here.

- **reports/**  
  Evaluation / visualisation code and the final project documentation report.

- **main.py**  
  Simple CLI entry point to run the full pipeline.

- **requirements.txt**  
  Python dependencies.


Mapping to Team Members
-----------------------

- **Member 1 – Data Collection & Preprocessing**
  - Works mainly in `src/data_preprocessing.py`
  - Responsible for reading the dataset, cleaning, handling missing values and preparing two‑month data.

- **Member 2 – Data Mining & Feature Engineering**
  - Works mainly in `src/data_mining_feature_engineering.py`
  - Responsible for peak usage detection, trends and basic feature engineering from date and time.

- **Member 3 – Machine Learning Model Development**
  - Works mainly in `models/model_training.py`
  - Builds Linear Regression and Random Forest Regressor models and prepares feature matrix X and target y.

- **Member 4 – Evaluation, Visualisation & Reporting**
  - Works mainly in `reports/evaluation_visualisation.py` and the report file in `reports/`.
  - Calculates evaluation metrics, creates plots and writes summary outputs.


Dataset Instructions
--------------------

1. Download the **Household Electric Power Consumption** dataset from the UCI Machine Learning Repository.  
2. Convert the file to CSV format if needed (the original is usually semicolon separated).  
3. Save the file as for example:

   - `data/household_power_consumption.csv`

4. The project code assumes the standard columns from the UCI dataset, including:

   - `Date`, `Time`, `Global_active_power`, `Global_reactive_power`,
   - `Voltage`, `Global_intensity`, `Sub_metering_1`, `Sub_metering_2`, `Sub_metering_3`.

5. Only **two months** of data are used inside the code (e.g. January and February 2007).


How to Run
----------

1. Create and activate a virtual environment (optional but recommended).

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Make sure the dataset is placed in the `data/` folder as described above.

4. Run the main script:

   ```bash
   python3 main.py
   ```

5. Follow the simple console menus.  
   The script will first show all CSV datasets in the `data/` folder and ask you
   to choose one by number. After processing it will:

   - Load and preprocess two months of data  
   - Perform data mining and feature engineering  
   - Train Linear Regression and Random Forest models  
   - Evaluate the models (MAE, RMSE, R²)  
   - Save plots and detailed text reports into a versioned `reports/` folder  
   - Offer a small menu so you can view the evaluation report, mining report
     or model summary directly in the terminal.


Notes
-----

- The code uses basic Python constructs, lists, dictionaries, sorting and searching algorithms to
  highlight **Data Structures & Algorithms** usage.
- The machine learning part uses **Linear Regression** and **Random Forest Regressor** from scikit‑learn.
- The project is meant to be simple, readable and suitable for MCA students, not a production system.

