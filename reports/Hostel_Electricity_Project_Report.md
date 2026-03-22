Hostel Electricity Usage Analysis & Prediction System
=====================================================

1. Abstract
-----------

This project presents an analysis and prediction system for hostel electricity usage.
The system uses the UCI Household Electric Power Consumption dataset and focuses on
two months of data. The main aim is to study daily and monthly consumption patterns
and to build simple regression models that can predict future usage. The work
combines data mining techniques such as trend analysis, peak usage detection and
outlier identification with machine learning techniques such as Linear Regression
and Random Forest Regressor. The final system provides visualisations, detailed
evaluation subgrades, error metrics and a simple command line interface suitable
for MCA-level academic work.


2. Introduction
---------------

Electricity is one of the most important utilities in hostels and residential
buildings. Rising energy costs and increasing demand make it necessary to monitor
and control electricity usage in a more systematic way. In many hostels the power
consumption is recorded but not analysed in depth. This project attempts to build
a small but complete system which can analyse past electricity consumption data
and predict future usage using basic data mining and machine learning techniques.

The project is designed for MCA students and focuses on clear structure and
understandable Python code instead of highly optimised industrial solutions.


3. Problem Statement
--------------------

Hostel administrators generally do not have a simple analytical tool to:

- Understand daily and monthly electricity usage patterns  
- Identify days with unusually high or low consumption  
- Predict future usage based on past data  

Without these insights it is difficult to plan for peak load, optimise schedules
or take corrective actions. The problem is to design and implement a small
software system that can analyse and predict hostel electricity usage using
historical consumption data.


4. Objectives
-------------

The main objectives of the project are:

- To collect and preprocess household power consumption data for two months  
- To perform data mining tasks such as peak usage detection, trend analysis and
  outlier detection  
- To engineer meaningful features from date and time information  
- To build regression models (Linear Regression and Random Forest Regressor) for
  electricity usage prediction  
- To evaluate the models using MAE, RMSE and R² score  
- To provide simple visualisations and detailed subgrade based evaluation reports  
- To demonstrate the use of basic data structures and algorithms in the context
  of data mining and machine learning  


5. Literature Overview
----------------------

Many research works and industrial systems deal with energy forecasting, smart
grids and load prediction. Most of these studies use advanced models such as
deep learning, complex time series methods or hybrid techniques. However, for
academic learning at MCA level, simpler methods are more suitable because they
allow students to clearly understand the concepts.

Linear Regression is one of the oldest and most widely used statistical methods
for prediction. Random Forest is a popular tree-based ensemble technique that
has been successfully used for regression and classification problems. Several
papers also show that basic feature engineering on date and time, together with
these simple models, can already provide reasonably good forecasting accuracy.

In this project we do not try to compete with the most advanced literature but
we adopt some basic ideas and apply them in a small and understandable system.


6. System Architecture (Textual Description)
-------------------------------------------

The system is organised into four logical parts, each roughly mapped to one team
member:

- **Data Collection & Preprocessing (Member 1)**  
  This part reads the dataset from a CSV file, creates a combined DateTime
  column, filters only two months of data and handles missing values.

- **Data Mining & Feature Engineering (Member 2)**  
  This part creates time-based features such as month, day, weekday, hour and
  is_weekend. It also builds daily and monthly usage summaries, detects peak
  usage days and finds outlier days using a simple z-score rule.

- **Machine Learning Model Development (Member 3)**  
  This part prepares the feature matrix X and target vector y, splits the data
  into training and testing sets and trains two models: Linear Regression and
  Random Forest Regressor.

- **Evaluation, Visualisation & Reporting (Member 4)**  
  This part calculates error metrics for both models, generates line and bar
  charts, creates actual vs predicted and feature importance graphs, and writes
  detailed subgrade-based reports into a versioned folder structure.

The main program `main.py` connects all these parts and provides a simple command
line interface to run the complete pipeline.


7. Methodology
--------------

The overall methodology followed in this work can be described in the following
steps:

1. **Data Collection**  
   The Household Electric Power Consumption dataset was downloaded from the UCI
   Machine Learning Repository. The file was converted into CSV format and
   placed in the `data` folder of the project.

2. **Data Preprocessing**  
   The dataset contains separate `Date` and `Time` columns. These were combined
   into a single `DateTime` column. Only two months (for example, January and
   February 2007) were kept for this project. Numeric columns were converted
   from string to numeric type and missing values were handled by simple
   strategies (dropping rows where target is missing and replacing other missing
   values with column means). The overall missing value percentage is also
   recorded for reporting.

3. **Feature Engineering**  
   From the `DateTime` column several additional features were created: month,
   day, weekday, hour and is_weekend. These features help the model to learn
   periodic patterns in the electricity usage.

4. **Data Mining and Trend Analysis**  
   Using both dictionaries and pandas group-by operations, daily and monthly
   total consumption values were calculated. Peak usage days were detected by
   sorting daily totals in descending order. A simple z-score method was used
   to flag unusually high consumption days as outliers. The hour of the day
   with the highest average load was also detected.

5. **Model Building**  
   A feature matrix X and target vector y were created. The data was divided into
   training and testing sets. Two models were trained: Linear Regression and
   Random Forest Regressor. Both models were used to predict electricity usage
   on the test set.

6. **Evaluation and Reporting**  
   Model performance was evaluated using Mean Absolute Error (MAE), Root Mean
   Squared Error (RMSE) and R² score. Simple line and bar charts were produced
   to show daily and monthly trends. Actual vs Predicted graphs and feature
   importance plots were generated. Detailed subgrade-based evaluation reports
   and mining/model summary reports were written into dataset-specific folders.


8. Data Structures & Algorithms Usage
-------------------------------------

To satisfy the academic requirement on Data Structures and Algorithms, the
project uses several basic concepts explicitly:

- **Arrays / Lists**  
  Lists are used to store pairs of (date, usage) values when computing peak
  usage days. Numpy arrays are also used for the feature matrix X and target
  vector y in the machine learning module.

- **Dictionaries (HashMaps)**  
  Daily electricity usage is first collected into a Python dictionary where the
  key is the date string and the value is the total consumption for that day.
  This shows how hash-based mappings can be used in data mining tasks.

- **Sorting**  
  A simple bubble sort algorithm is implemented to sort the list of (date,
  usage) pairs in descending order of consumption. This is used to rank peak
  usage days. Although Python has built-in sort functions, bubble sort is kept
  here for educational purposes.

- **Searching Techniques**  
  A linear search function is implemented to search for a particular date in the
  list of daily usage values. This helps to demonstrate how searching works on
  arrays/lists.

- **Tree-based Model**  
  The Random Forest Regressor model used in the machine learning part is based
  on decision trees. It is an ensemble of many regression trees and therefore
  satisfies the requirement of a tree-based model.

- **Matrix Representation**  
  The feature matrix X and target vector y are represented using numpy arrays.
  This shows how matrices and vectors are used in practical machine learning
  implementations.


9. Machine Learning Techniques Used
-----------------------------------

Two regression models are implemented in this project:

1. **Linear Regression**  
   Linear Regression assumes a linear relationship between the input features
   and the target variable. It is simple, easy to interpret and forms the
   baseline model in this project.

2. **Random Forest Regressor**  
   Random Forest is an ensemble of decision trees. Each tree is trained on a
   random subset of data and features. The final prediction is an average of the
   predictions from all trees. This model can capture non-linear relationships
   and usually performs better than simple linear regression on complex data.

For both models the same feature matrix X and target vector y are used. The
train-test split ensures that the models are evaluated on unseen data.


10. Results
-----------

The exact numeric results depend on the particular two months of data selected
and on the random split of training and testing samples. The program prints a
quick view of MAE, RMSE and R² for both models on the console. For the example
dataset used during testing, the Random Forest model achieved slightly lower
error and higher R² score than the Linear Regression model.

The generated plots show the overall daily and monthly usage patterns, which can
help administrators to visually understand which days or months have higher
consumption. The actual vs predicted graph confirms that the predicted values
closely follow the real usage curve.


11. Subgrade Evaluation Explanation
-----------------------------------

To make the evaluation more structured, the project introduces a **Subgrade
Evaluation System**. Instead of giving only overall error numbers, the system
divides the evaluation into four clear sub-parts:

- **A. Model Performance Subgrade**  
  This section reports MAE, RMSE and R² for both Linear Regression and Random
  Forest models. It also provides a simple ranking of the models based on RMSE,
  so that it is easy to see which model currently performs better.

- **B. Data Quality Subgrade**  
  This section reports the approximate percentage of missing values in the raw
  dataset and the number of detected outlier days. It also gives a short text
  explanation of how missing values are handled and how the final cleaned data
  is obtained.

- **C. Data Mining Subgrade**  
  This section summarises the most important patterns from the data mining
  stage, such as the highest consumption day, the hour of maximum average load
  and the month with the highest total usage. It gives a simple interpretation
  of the daily and monthly trends.

- **D. Prediction Accuracy Subgrade**  
  This section explains how well the model predictions follow the actual values.
  It includes a text summary of average and maximum errors and refers to the
  actual vs predicted plot for visual confirmation.

All these subgrades are written in simple text format inside the
`evaluation_report.txt` file for each dataset and date.


12. Report Storage Architecture
-------------------------------

The reporting system has been upgraded to store analysis results in a structured
and versioned way. For each dataset and for each run date, a separate folder is
created automatically with the following pattern:

`reports/<dataset_name>/<YYYY-MM-DD>/`

Inside this folder three main text reports are saved:

- `evaluation_report.txt` – contains the four subgrade sections described above  
- `mining_report.txt` – focuses on peak days, peak hour, monthly usage and outlier days  
- `model_summary.txt` – describes dataset size, features used and basic model details  

All graphs are stored in a subfolder:

`reports/<dataset_name>/<YYYY-MM-DD>/graphs/`

This folder contains the daily trend plot, monthly trend plot, actual vs
predicted comparison graph and feature importance graph.


13. Folder Structure Explanation
--------------------------------

The important folders in the project are as follows:

- `data/` – contains the input CSV datasets.  
- `src/` – contains preprocessing and data mining code.  
- `models/` – contains machine learning model code.  
- `reports/` – contains reporting code and the generated report folders.  

Inside `reports/` the structure for analysis outputs is:

- `reports/<dataset_name>/<YYYY-MM-DD>/evaluation_report.txt`  
- `reports/<dataset_name>/<YYYY-MM-DD>/mining_report.txt`  
- `reports/<dataset_name>/<YYYY-MM-DD>/model_summary.txt`  
- `reports/<dataset_name>/<YYYY-MM-DD>/graphs/*.png`  

This structure makes it easy to find all outputs related to a particular run of
the system on a specific dataset and date.


14. Justification of Versioned Analysis Storage
-----------------------------------------------

Storing analysis results in a versioned way (by dataset name and run date) has
several advantages:

- It allows students to compare different runs of the system without overwriting
  older reports and graphs.  
- It keeps analysis for different datasets clearly separated, which is useful
  when testing the system on multiple hostel or household datasets.  
- It behaves like a simple history or log of experiments, which is a good
  practice in data science and machine learning projects.  
- It also makes the project easier to explain during viva or presentation,
  because the examiner can directly open a particular date folder and see all
  related outputs.

Overall, the versioned storage design is still simple enough for MCA students,
but it gives the project a more organised and realistic feeling.


15. Conclusion
--------------

This project has successfully implemented a small but complete system for hostel
electricity usage analysis and prediction. Using a public dataset, the system
performs preprocessing, feature engineering, data mining, regression modelling
and detailed evaluation in a clear and modular way. The use of basic data
structures, algorithms and subgrade-based evaluation makes the project suitable
for MCA students who are learning both theoretical and practical aspects of
computer science.

While the models used are simple, they still provide useful insights and can be
extended further. The project demonstrates how data mining and machine learning
techniques can be combined with a clear reporting structure to support decision
making in resource management.


16. Future Scope
----------------

There are several possible extensions and improvements to this work:

- Using more advanced time series models or deep learning approaches  
- Including weather data (temperature, humidity) as additional features  
- Building a small web-based dashboard instead of a simple CLI  
- Adding automatic alert generation for extreme outlier days  
- Extending the dataset to cover a full year or multiple years for better
  pattern discovery  
- Integrating the system with real hostel meter readings for live monitoring  

These extensions can be considered for future academic projects or for
deployment in real hostels.


17. Team Contribution
----------------------

The project work is divided into four members as follows:

- **Member 1 – Data Collection & Preprocessing**  
  - Downloaded and organised the dataset in the `data` folder.  
  - Implemented the data loading and preprocessing functions in
    `src/data_preprocessing.py`.  
  - Handled missing values and prepared the final cleaned dataset for further
    analysis.

- **Member 2 – Data Mining & Feature Engineering**  
  - Implemented feature engineering functions and created time-based features in
    `src/data_mining_feature_engineering.py`.  
  - Performed peak usage detection, daily and monthly trend analysis, peak hour
    detection and outlier detection using basic algorithms and data structures.

- **Member 3 – Machine Learning Model Development**  
  - Implemented the machine learning pipeline in `models/model_training.py`.  
  - Prepared the feature matrix and target vector, performed train-test split
    and trained Linear Regression and Random Forest Regressor models.

- **Member 4 – Evaluation, Visualisation & Reporting**  
  - Implemented evaluation and plotting functions in
    `reports/evaluation_visualisation.py`.  
  - Generated numerical metrics, plots and detailed subgrade-based reports.  
  - Prepared this project report and made sure that the results are clearly
    documented for academic submission.

