# Portuguese Bank Marketing -- Customer Subscription Prediction

## Project Overview

This project uses the Portuguese Bank's direct marketing campaign data
to build and compare machine learning classification models. The goal is
to predict whether a customer will subscribe to a term deposit (`yes` or
`no`) after a marketing campaign.

The analysis follows a complete workflow: data loading, data quality
checks, exploratory data analysis, feature engineering, preprocessing,
model training, model comparison, evaluation, and business
recommendations.

## Objectives

-   Understand customer and campaign characteristics.
-   Explore patterns associated with term-deposit subscriptions.
-   Prepare numerical and categorical data for machine learning.
-   Train and compare multiple classification algorithms.
-   Evaluate model performance using metrics suited to an imbalanced
    classification problem.
-   Identify high-priority customers for future marketing campaigns.

## Dataset

The notebook loads `bank-additional-full.csv` using a semicolon (`;`)
delimiter. The target column is `y`, which represents whether the
customer subscribed to a term deposit:

-   `yes` -- customer subscribed.
-   `no` -- customer did not subscribe.

The notebook's original dataset path is specific to the computer on
which it was created. Update `DATA_PATH` in the dataset-loading cell to
the location of your own CSV file before running the notebook.

Example, if the CSV is in the same folder as the notebook:

``` python
DATA_PATH = "bank-additional-full.csv"
df = pd.read_csv(DATA_PATH, sep=";")
```

Keep the CSV file in the project folder or update the path to its actual
location.

## Project Workflow

### 1. Data loading and understanding

-   Load the CSV file with Pandas.
-   Review dataset dimensions, column names, data types, and descriptive
    statistics.

### 2. Data quality assessment and cleaning

-   Check missing values.
-   Identify and remove exact duplicate records.
-   Review `unknown` values in categorical columns.
-   Examine the distribution of the target variable.

### 3. Exploratory Data Analysis (EDA)

The notebook explores: - Term-deposit subscription distribution. -
Customer age and age by subscription outcome. - Customer distribution by
job, marital status, and education. - Subscription rate by job and
month. - Subscription outcomes by previous campaign result. -
Correlations between numerical variables. - Pairwise relationships among
selected numerical variables.

### 4. Feature engineering and preparation

-   Create `previously_contacted` from `pdays` (`pdays != 999`).
-   Separate predictors from the target column `y`.
-   Remove `duration` from the predictors because call duration is only
    known after the call and would not be available when deciding whom
    to contact.
-   Encode the target as `0` for `no` and `1` for `yes`.
-   Split the data into training and test sets using a stratified 80:20
    split and random state 42.

### 5. Preprocessing

A Scikit-learn `ColumnTransformer` applies separate transformations: -
Numerical features: median imputation followed by standard scaling. -
Categorical features: most-frequent imputation followed by one-hot
encoding. - `OneHotEncoder(handle_unknown="ignore")` allows the pipeline
to handle categories not seen during training.

### 6. Machine learning models

The notebook trains and compares six classifiers:

1.  Logistic Regression
2.  Decision Tree
3.  Random Forest
4.  Extra Trees
5.  K-Nearest Neighbors (KNN)
6.  Linear Support Vector Machine (Linear SVM)

To reduce computation, KNN is trained on a stratified sample of the
training data (up to 6,000 observations per class, subject to the
available class count). The other models use the full training set.
Class weighting is used in several models to address class imbalance.

### 7. Model evaluation and comparison

Models are compared using:

  -----------------------------------------------------------------------
  Metric                              Meaning
  ----------------------------------- -----------------------------------
  Accuracy                            Overall proportion of correct
                                      predictions.

  Precision                           Proportion of predicted subscribers
                                      who actually subscribed.

  Recall                              Proportion of actual subscribers
                                      correctly identified.

  F1-score                            Harmonic mean of precision and
                                      recall.

  ROC-AUC                             Ability to rank positive cases
                                      above negative cases across
                                      thresholds.

  PR-AUC                              Precision-recall performance,
                                      particularly informative for an
                                      imbalanced positive class.
  -----------------------------------------------------------------------

The notebook sorts models by PR-AUC and selects the highest-ranked model
as the initial candidate. It then produces a classification report,
confusion matrix, ROC curve, and precision-recall curve for that
candidate.

**Important:** The selected model is an initial candidate based on the
test-set comparison, not proof that it is ready for production. Further
validation and threshold selection should be completed before
operational use.

### 8. Customer targeting analysis

The candidate model's prediction scores are ranked from highest to
lowest. The notebook examines the top 10%, 20%, and 30% of scored test
customers, reporting the group size, precision, and number of actual
subscribers found.

### 9. Business recommendations

The notebook presents recommendations covering: - Prioritising customers
with higher predicted subscription scores. - Customer segmentation by
characteristics such as job, age, and education. - Reviewing months with
stronger historical subscription rates. - Evaluating communication
channels. - Using previous campaign outcomes. - Avoiding excessive
contact frequency. - Supporting marketing decisions with predictive
modelling. - Monitoring campaign performance and updating the model.

### 10. Prediction versus actual analysis

The notebook compares predicted and actual subscription labels, counts
correct and incorrect predictions, visualises the comparison, and
calculates prediction accuracy.

## Technologies and Libraries

-   Python
-   Jupyter Notebook
-   NumPy
-   Pandas
-   Matplotlib
-   Seaborn
-   Scikit-learn

## Requirements

Install the required packages:

``` bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## How to Run the Project

1.  Download or clone this repository.

2.  Place `bank-additional-full.csv` in the project folder (or update
    the path in the notebook).

3.  Install the required Python libraries.

4.  Open a terminal in the project folder and start Jupyter:

    ``` bash
    jupyter notebook
    ```

5.  Open `Portuguese_Bank_Project_Complete.ipynb`.

6.  Run the notebook cells from top to bottom.

## Repository Structure

A simple project structure is:

``` text
Portuguese-Bank-Marketing-Project/
│
├── Portuguese_Bank_Project_Complete.ipynb
├── bank-additional-full.csv
└── README.md
```

If the dataset cannot be redistributed or is too large for GitHub, do
not commit it. Instead, include instructions in this README explaining
where to obtain it and where to place it locally.

## Key Project Considerations

-   The target classes are not necessarily balanced; therefore, accuracy
    should not be used as the only selection metric.
-   The `duration` feature is intentionally excluded to avoid using
    information that would only be available after a call.
-   The preprocessing steps are placed inside Scikit-learn pipelines to
    ensure they are fitted using training data and applied consistently
    to test data.
-   The test-set results are estimates of model performance. A separate
    validation strategy, threshold tuning, and monitoring are
    recommended before deployment.
-   Customer targeting recommendations should be assessed through
    controlled campaign testing and appropriate privacy and consent
    practices.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for
predicting term-deposit subscription from Portuguese bank marketing
campaign data. It combines data cleaning, exploratory analysis, feature
engineering, preprocessing, six classification models, model evaluation,
customer ranking, and business recommendations. The resulting analysis
can help a marketing team investigate customer response patterns and
prioritise outreach, subject to further validation before real-world
deployment.
