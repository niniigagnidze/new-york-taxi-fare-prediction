# NYC Taxi Fare Prediction

This project aims to predict taxi fares in New York City using a machine learning approach. It includes data loading, exploratory data analysis (EDA), robust data cleaning (including outlier removal), feature engineering, and training of multiple regression models, with a focus on Gradient Boosting (LightGBM).

## Table of Contents

-   [Project Overview](#project-overview)
-   [Dataset](#dataset)
-   [Features](#features)
-   [Installation](#installation)
-   [Usage](#usage)
-   [Data Cleaning Details](#data-cleaning-details)
-   [Feature Engineering Details](#feature-engineering-details)
-   [Models Used](#models-used)
-   [Results](#results)
-   [Future Improvements](#future-improvements)
-   [License](#license)

## Project Overview

The goal of this project is to accurately predict the `fare_amount` for taxi rides in NYC. We leverage historical taxi trip data, focusing on pickup/dropoff locations, timestamps, and passenger counts. The project follows a standard machine learning workflow:
1.  Data Loading
2.  Exploratory Data Analysis (EDA)
3.  Data Cleaning (including handling missing values, invalid coordinates, passenger counts, and outliers using IQR)
4.  Feature Engineering (deriving time-based features, Haversine and Manhattan distances, and proximity to major NYC airports)
5.  Model Training and Validation (using Linear Regression and LightGBM)
6.  Model Selection and Final Training
7.  Prediction Generation and Submission

## Dataset

The project uses two CSV files:
-   `data/train.csv`: Contains the training data with `fare_amount`.
-   `data/test.csv`: Contains the test data for which `fare_amount` predictions need to be made.

For efficiency and to manage memory, only a fraction (500,000 rows) of the training data is loaded initially.

## Features

The following features are used for model training:

### Original Features
-   `pickup_longitude`: Longitude of the pickup location.
-   `pickup_latitude`: Latitude of the pickup location.
-   `dropoff_longitude`: Longitude of the dropoff location.
-   `dropoff_latitude`: Latitude of the dropoff location.
-   `passenger_count`: Number of passengers in the taxi.

### Engineered Features
-   `hour`: Hour of the day when the trip started.
-   `day_of_week`: Day of the week (0 for Monday, 6 for Sunday).
-   `month`: Month of the year.
-   `year`: Year of the trip.
-   `distance_haversine`: Great-circle distance (in kilometers) between pickup and dropoff locations.
-   `distance_manhattan`: Manhattan distance (sum of absolute differences in latitude and longitude converted to km) between pickup and dropoff locations.
-   `pickup_distance_to_jfk`: Haversine distance from pickup location to JFK Airport.
-   `dropoff_distance_to_jfk`: Haversine distance from dropoff location to JFK Airport.

## Installation

To run this project, you'll need Python 3 and the following libraries. You can install them using pip:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm
```

If you encounter issues with `pip`, try `python -m pip install lightgbm` or `py -m pip install lightgbm`.

## Usage

1.  **Place Data:** Make sure your `train.csv` and `test.csv` files are in a directory named `data/` within your project's root.
2.  **Run the Script:** Execute the Python script.

    ```bash
    python your_script_name.py
    ```

    (Replace `your_script_name.py` with the actual name of your Python file.)

The script will perform all the steps from data loading to generating predictions and saving them in a `submission.csv` file. It will also display various information and plots during execution.

## Data Cleaning Details

The `clean_data` function performs several crucial cleaning steps:

-   **Missing Values:** Rows with any missing values (`NaN`) are removed.
-   **Invalid Coordinates:** Trips with pickup/dropoff coordinates falling outside a rough geographical bounding box for the NYC area are removed.
    -   `pickup_longitude`, `dropoff_longitude` between -75 and -73
    -   `pickup_latitude`, `dropoff_latitude` between 40 and 42
-   **Invalid Passenger Counts:** Trips with passenger counts outside the range of 1 to 6 (inclusive) are removed.
-   **Invalid Fare Amounts:** For the training data, trips with `fare_amount` less than $2.50 or greater than $200 are removed.
-   **Outlier Removal (IQR Method):**
    -   **Fare Amount:** Outliers in `fare_amount` are identified and removed using the Interquartile Range (IQR) method (values outside $Q1 - 1.5 \times IQR$ and $Q3 + 1.5 \times IQR$).
    -   **Haversine Distance:** Outliers in the calculated `distance_haversine` are also removed using the IQR method. A temporary distance column is created for this purpose during cleaning.
    -   Lower bounds for both fare and distance are capped at 0, as they cannot be negative.

## Feature Engineering Details

The `create_features` function generates several new features to help the models capture important patterns:

-   **Temporal Features:**
    -   `hour`: Extracts the hour of the day from `pickup_datetime`.
    -   `day_of_week`: Extracts the day of the week.
    -   `month`: Extracts the month.
    -   `year`: Extracts the year.
-   **Distance Features:**
    -   `distance_haversine`: Calculates the straight-line distance between pickup and dropoff using the Haversine formula (in kilometers).
    -   `distance_manhattan`: Calculates the Manhattan (or Taxicab) distance.
-   **Airport Proximity Features:**
    -   Calculates the Haversine distance from both the pickup and dropoff locations to **John F. Kennedy International Airport (JFK)**.
    -   (Note: For simplicity, only JFK distances are included in the provided code, but similar features could be added for LaGuardia (LGA) and Newark Liberty International (EWR) airports using their respective coordinates: `LGA: (40.7769, -73.8740)`, `EWR: (40.6895, -74.1745)`). These features help capture the unique fare structures and travel characteristics associated with airport trips.

## Models Used

Two regression models are trained and evaluated:

1.  **Linear Regression:** A basic linear model serving as a baseline.
2.  **LightGBM (Light Gradient Boosting Machine):** A highly efficient gradient boosting framework known for its speed and accuracy on tabular data.
    -   **Parameters:** `n_estimators=500`, `learning_rate=0.05`, `random_state=42`, `n_jobs=-1`.

The model with the lowest Root Mean Squared Error (RMSE) on the validation set is selected as the `best_model` and retrained on the full training dataset before generating final predictions.

## Results

The script outputs:
-   Shapes of the datasets.
-   Data information and target variable statistics.
-   Missing values summary.
-   Comparison of training set size before and after cleaning.
-   List of new features created.
-   Training and validation RMSE and MAE for both Linear Regression and LightGBM.
-   The name of the selected best model.
-   Statistics of the final `fare_amount` predictions.
-   Plots for:
    -   Fare Amount Distribution
    -   Feature Importance (if the best model is LightGBM or another tree-based model)
    -   Actual vs. Predicted Fares on the validation set.

