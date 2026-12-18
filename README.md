
# 🎓 DropoutAlert – Student Dropout Prediction System

An end-to-end Machine Learning project that predicts student dropout risk using demographic, academic, financial, and behavioral information. The system compares multiple supervised machine learning algorithms to identify students who may be at risk of dropping out, supporting early intervention and informed academic decision-making.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Project Objectives](#-project-objectives)
4. [Key Features](#-key-features)
5. [Dataset Description](#-dataset-description)
6. [Exploratory Data Analysis](#-exploratory-data-analysis-eda)
7. [Data Preprocessing](#-data-preprocessing)
8. [Machine Learning Algorithms](#-machine-learning-algorithms)
9. [Model Evaluation Metrics](#-model-evaluation-metrics)
10. [Model Comparison](#-model-comparison)
11. [Project Structure](#-project-structure)
12. [Technologies and Libraries](#-technologies-and-libraries)
13. [Installation and Setup](#-installation-and-setup)
14. [How to Run](#-how-to-run-the-project)
15. [Output and Visualizations](#-output-and-visualizations)
16. [Saved Models](#-saved-models)
17. [Key Findings](#-key-findings)
18. [Limitations](#-limitations)
19. [Future Enhancements](#-future-enhancements)
20. [Disclaimer](#-disclaimer)
21. [Author](#-author)

---

## 🎯 Project Overview

DropoutAlert is a machine learning-based student dropout prediction system developed to identify students who are potentially at risk of discontinuing their education.

The project uses student-related information, including academic performance, attendance, financial circumstances, demographic characteristics, and behavioral indicators, to train and evaluate different classification models.

Five supervised machine learning algorithms are implemented:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

The models are evaluated using multiple performance metrics, including Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices.

The primary focus is on identifying students belonging to the Dropout class rather than relying solely on overall prediction accuracy.

## ❗ Problem Statement

Student dropout is a significant challenge for educational institutions. Students may discontinue their education because of academic difficulties, financial problems, insufficient attendance, stress, or other personal and institutional factors.

Traditional approaches often identify students at risk only after their academic performance has significantly declined or they have already discontinued their studies.

There is a need for an automated system that can analyze student-related data and identify potential dropout risks at an earlier stage.

DropoutAlert addresses this problem through machine learning classification techniques, allowing institutions to identify potentially at-risk students and provide timely academic guidance and support.

## 🎯 Project Objectives

1. Analyze student demographic, academic, financial, and behavioral information.
2. Perform Exploratory Data Analysis (EDA) to understand patterns and relationships in the dataset.
3. Clean and preprocess the dataset for machine learning.
4. Implement five different supervised classification algorithms.
5. Train and optimize models using cross-validation and hyperparameter tuning.
6. Evaluate models using multiple classification performance metrics.
7. Compare model performance to identify the most suitable algorithm.
8. Generate visualizations to understand model performance and important features.
9. Save trained machine learning models for future use.
10. Support early identification of students who may require academic assistance.

## ✨ Key Features

- Student dropout risk classification.
- Analysis of demographic and academic attributes.
- Exploratory Data Analysis and data visualization.
- Data cleaning and preprocessing.
- Implementation of five machine learning algorithms.
- Stratified 5-Fold Cross-Validation.
- Hyperparameter optimization using GridSearchCV.
- Model comparison using multiple evaluation metrics.
- Confusion matrix visualization.
- Feature importance analysis.
- Saving trained models using Joblib.
- Automated execution of the complete training pipeline.

## 📊 Dataset Description

**Dataset:** `student_dropout_dataset_v3.csv`

**Source:** Student Dropout Prediction Dataset (Kaggle).

The dataset contains:

| Attribute | Description |
|---|---|
| Total Records | 10,000 students |
| Total Columns | 19 |
| Input Features | 18 |
| Target Variable | 1 binary classification target |
| Classification Type | Binary Classification |

### Target Variable

The target variable represents whether a student is retained or has dropped out.

| Class | Label | Description |
|---|---|---|
| 0 | Retained | Student continues education |
| 1 | Dropout | Student has dropped out |

### Target Distribution

- Retained: 7,646 students (76.46%)
- Dropout: 2,354 students (23.54%)

The dataset is imbalanced because the number of retained students is considerably higher than the number of dropout students.

Therefore, evaluating models using accuracy alone may produce misleading results. Recall and F1-Score for the Dropout class are particularly important.

### Dataset Features

| Category | Features |
|---|---|
| Demographic | Age, Gender, Parental_Education |
| Academic | GPA, Semester_GPA, CGPA, Semester, Department |
| Academic Engagement | Study_Hours_per_Day, Attendance_Rate, Assignment_Delay_Days |
| Financial | Family_Income, Scholarship, Part_Time_Job |
| Access | Internet_Access |
| Wellbeing | Stress_Index |
| Logistics | Travel_Time_Minutes |
| Engineered | GPA_Trend, Academic_Engagement |

**Note:** `Student_ID` is an identifier and is excluded from model training.

## 🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the dataset before training machine learning models.

### 1. Target Distribution

Examines the number of students in the Retained and Dropout categories to identify class imbalance.

### 2. Correlation Analysis

A correlation heatmap is generated to understand relationships between numerical features.

Some important observed relationships include:

- GPA: approximately -0.46 correlation with dropout.
- Semester_GPA: approximately -0.45.
- CGPA: approximately -0.44.
- Attendance_Rate: approximately -0.16.
- Stress_Index: approximately +0.26.

Negative correlations indicate that higher academic performance and attendance are associated with lower dropout risk in the dataset.

Positive correlation indicates that higher stress levels are associated with increased dropout risk.

### 3. Feature Comparison

Student attributes are analyzed to understand how different characteristics relate to dropout outcomes.

### 4. Feature Importance

Feature importance analysis is used to identify which attributes contribute most to the predictions of the Random Forest model.

## ⚙️ Data Preprocessing

Data preprocessing prepares raw student information for machine learning algorithms.

### 1. Data Cleaning

- Checks missing values.
- Removes unnecessary identifiers.
- Checks duplicate records and feature profiles.
- Prepares numerical and categorical attributes.

### 2. Missing Value Handling

Missing values are handled using `SimpleImputer`.

- Numerical features: Median imputation.
- Categorical features: Most frequent value imputation.

### 3. Feature Engineering

Additional features are created to capture useful academic information.

**GPA Trend:**

```python
GPA_Trend = Semester_GPA - CGPA
```

This feature represents the difference between recent semester performance and cumulative academic performance.

**Academic Engagement:**

```python
Academic_Engagement = (Attendance_Rate / 100) * Study_Hours_per_Day
```

This feature combines attendance and daily study hours into an engagement indicator.

### 4. Numerical Feature Scaling

`StandardScaler` is applied to numerical features to standardize their values.

This is particularly important for:

- Logistic Regression
- K-Nearest Neighbors
- Support Vector Machine

### 5. Categorical Encoding

Categorical attributes are converted into numerical representations.

- Ordinal Encoding for ordered categories and binary attributes.
- One-Hot Encoding for nominal categories such as Department.

### 6. Handling Class Imbalance

The project uses class weighting to give additional importance to the minority Dropout class.

```python
class_weight="balanced"
```

This helps reduce the tendency of models to favor the majority Retained class.

### 7. Train-Test Split

The dataset is divided using stratified sampling:

- Training data: 70% (7,000 records).
- Testing data: 30% (3,000 records).

Stratification preserves the original class distribution in both sets.

### 8. Cross-Validation

Stratified 5-Fold Cross-Validation is used during model tuning.

The training data is divided into five folds. Each fold is used once for validation while the remaining four folds are used for training.

This provides a more reliable estimate of model performance.

### 9. Preventing Data Leakage

Preprocessing operations are incorporated into machine learning pipelines so that statistical transformations are fitted on training data rather than the complete dataset.

This helps prevent information from the test set from influencing model training.

## 🤖 Machine Learning Algorithms

Five supervised machine learning classification algorithms are implemented.

### 1. Logistic Regression

Logistic Regression is a classification algorithm that estimates the probability of a student belonging to a particular class.

It uses the logistic function to generate probabilities between 0 and 1.

**Advantages:**

- Simple and computationally efficient.
- Easy to interpret.
- Provides probability estimates.
- Suitable as a classification baseline.

### 2. Decision Tree

Decision Tree is a tree-based classification algorithm that makes predictions through a sequence of decision rules.

It divides the dataset into smaller groups based on feature values.

**Advantages:**

- Easy to understand.
- Handles different types of features.
- Captures non-linear relationships.
- Provides interpretable decision paths.

### 3. Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a final prediction.

Each tree is trained using different samples and feature combinations.

The final classification is determined through majority voting.

**Advantages:**

- Reduces overfitting compared with an individual decision tree.
- Handles complex relationships.
- Provides feature importance scores.
- Offers robust classification performance.

### 4. K-Nearest Neighbors (KNN)

KNN is a distance-based classification algorithm that predicts the class of a new observation by examining its nearest neighboring observations.

It calculates distances between data points and assigns the majority class among the selected neighbors.

**Advantages:**

- Simple to understand.
- Does not require a complex training process.
- Can capture non-linear decision boundaries.

Feature scaling is important because KNN relies on distance calculations.

### 5. Support Vector Machine (SVM)

Support Vector Machine is a supervised learning algorithm that identifies an optimal decision boundary, called a hyperplane, to separate different classes.

It aims to maximize the margin between the classes.

**Advantages:**

- Effective in high-dimensional feature spaces.
- Can model complex decision boundaries using kernels.
- Suitable for classification problems.

## 📈 Model Evaluation Metrics

The models are evaluated using multiple performance metrics.

### 1. Accuracy

Measures the percentage of total predictions that are correct.

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

### 2. Precision

Measures how many students predicted as Dropout actually belong to the Dropout class.

```text
Precision = TP / (TP + FP)
```

### 3. Recall

Measures how many actual dropout students are correctly identified.

```text
Recall = TP / (TP + FN)
```

Recall is especially important in this project because missing an at-risk student may prevent timely intervention.

### 4. F1-Score

The harmonic mean of Precision and Recall.

```text
F1 = 2 * (Precision * Recall) / (Precision + Recall)
```

It balances the trade-off between Precision and Recall.

### 5. ROC-AUC

ROC-AUC measures how effectively a model distinguishes between the two classes across different classification thresholds.

A higher ROC-AUC generally indicates better class discrimination.

### 6. Confusion Matrix

A confusion matrix provides a detailed breakdown of correct and incorrect predictions.

| | Predicted Dropout | Predicted Retained |
|---|---|---|
| Actual Dropout | True Positive (TP) | False Negative (FN) |
| Actual Retained | False Positive (FP) | True Negative (TN) |

- **TP:** Correctly predicted dropout student.
- **TN:** Correctly predicted retained student.
- **FP:** Retained student incorrectly predicted as dropout.
- **FN:** Dropout student incorrectly predicted as retained.

## 🏆 Model Comparison

The following results represent the benchmark reported for this project's dataset and model experiments.

| Model | Accuracy | Dropout Precision | Dropout Recall | Dropout F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 74.70% | 47.61% | 74.65% | 0.5814 | 0.8178 |
| Random Forest | 76.63% | 50.26% | 68.84% | 0.5810 | 0.8025 |
| SVM | 74.27% | 47.08% | 75.50% | 0.5800 | 0.8170 |
| Decision Tree | 74.37% | 46.76% | 64.45% | 0.5420 | 0.7897 |
| KNN | 78.60% | 59.09% | 29.46% | 0.3932 | 0.7731 |

**Note:** These are previously documented benchmark results. Re-running the pipeline may produce different results depending on hyperparameters, random state, and implementation.

### Best Model: Logistic Regression

Logistic Regression was selected as the preferred model based on the reported experimental results.

Reasons:

1. Highest Dropout F1-Score: 0.5814.
2. Strong Dropout Recall: 74.65%.
3. Highest ROC-AUC: 0.8178.
4. Computational efficiency and interpretability.

It correctly identified 527 out of 706 actual dropout students in the reported test evaluation.

### Why Not KNN?

Although KNN achieved the highest accuracy of 78.60%, its Dropout Recall was only 29.46%.

This means it failed to identify many students who actually belonged to the Dropout class.

Therefore, the model with the highest accuracy is not necessarily the most appropriate model for an early warning system.

For this project, identifying at-risk students is more important than maximizing overall accuracy.

## 📁 Project Structure

```text
DropoutAlert/
│
├── data/
│   └── student_dropout_dataset_v3.csv
│
├── src/
│   ├── preprocessing.py
│   ├── train_logistic_regression.py
│   ├── train_decision_tree.py
│   ├── train_random_forest.py
│   ├── train_knn.py
│   ├── train_svm.py
│   └── utils.py
│
├── outputs/
│   ├── plots/
│   │   ├── 1_target_distribution.png
│   │   ├── 2_correlation_heatmap.png
│   │   ├── 3_class_attribute_comparison.png
│   │   ├── 4_feature_importance.png
│   │   ├── 5_model_comparison_chart.png
│   │   ├── cm_decision_tree.png
│   │   ├── cm_knn.png
│   │   ├── cm_logistic_regression.png
│   │   ├── cm_random_forest.png
│   │   └── cm_svm.png
│   │
│   ├── saved_models/
│   │   ├── decision_tree.joblib
│   │   ├── knn.joblib
│   │   ├── logistic_regression.joblib
│   │   ├── random_forest.joblib
│   │   └── svm.joblib
│   │
│   └── model_comparison.csv
│
├── run_all.py
└── README.md
```

### File Descriptions

| File | Responsibility |
|---|---|
| `run_all.py` | Main entry point for executing the complete project pipeline. |
| `preprocessing.py` | Handles dataset loading, cleaning, feature preparation, and preprocessing. |
| `train_logistic_regression.py` | Trains and evaluates Logistic Regression. |
| `train_decision_tree.py` | Trains and evaluates Decision Tree. |
| `train_random_forest.py` | Trains and evaluates Random Forest. |
| `train_knn.py` | Trains and evaluates KNN. |
| `train_svm.py` | Trains and evaluates SVM. |
| `utils.py` | Contains shared evaluation and output utilities. |
| `model_comparison.csv` | Stores model comparison results. |
| `saved_models/` | Contains serialized trained machine learning models. |
| `plots/` | Stores generated EDA and model evaluation visualizations. |

## 🛠 Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning algorithms and preprocessing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| Joblib | Saving and loading trained models |

## 🚀 Installation and Setup

Follow these steps to run the project on your local machine.

### Step 1: Clone the Repository

```bash
git clone https://github.com/ErujKashif/DropoutAlert.git
```

### Step 2: Navigate to the Project Directory

```bash
cd DropoutAlert
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

## ▶️ How to Run the Project

After installing the dependencies, execute the main Python file:

```bash
python run_all.py
```

The main execution file runs the project workflow.

The pipeline includes:

1. Loading the student dataset.
2. Preparing and preprocessing the data.
3. Performing Exploratory Data Analysis.
4. Splitting the data into training and testing sets.
5. Training the five classification models.
6. Performing model evaluation and comparison.
7. Generating performance visualizations.
8. Saving the trained models.
9. Exporting model comparison results.

Generated outputs are stored in the `outputs/` directory.

## 📊 Output and Visualizations

### 1. Target Distribution

Displays the distribution of Retained and Dropout students.

![Target Distribution](outputs/plots/1_target_distribution.png)

### 2. Correlation Heatmap

Shows the relationships between numerical features and helps identify potentially important attributes.

![Correlation Heatmap](outputs/plots/2_correlation_heatmap.png)

### 3. Class Attribute Comparison

Compares selected student attributes across the target classes.

![Class Attribute Comparison](outputs/plots/3_class_attribute_comparison.png)

### 4. Feature Importance

Displays the relative importance of features in the Random Forest model.

![Feature Importance](outputs/plots/4_feature_importance.png)

### 5. Model Comparison Chart

Provides a visual comparison of the performance of the five machine learning algorithms.

![Model Comparison](outputs/plots/5_model_comparison_chart.png)

### 6. Confusion Matrices

**Logistic Regression**

![Logistic Regression Confusion Matrix](outputs/plots/cm_logistic_regression.png)

**Decision Tree**

![Decision Tree Confusion Matrix](outputs/plots/cm_decision_tree.png)

**Random Forest**

![Random Forest Confusion Matrix](outputs/plots/cm_random_forest.png)

**KNN**

![KNN Confusion Matrix](outputs/plots/cm_knn.png)

**SVM**

![SVM Confusion Matrix](outputs/plots/cm_svm.png)

## 💾 Saved Models

Trained models are saved using Joblib in the `outputs/saved_models/` directory.

The saved models include:

- `logistic_regression.joblib`
- `decision_tree.joblib`
- `random_forest.joblib`
- `knn.joblib`
- `svm.joblib`

These files allow trained model objects to be loaded again without repeating the complete training process.

**Example of loading a saved model:**

```python
import joblib

model = joblib.load(
    "outputs/saved_models/logistic_regression.joblib"
)
```

For reliable predictions on new student records, the complete fitted preprocessing pipeline must also be available and applied consistently.

## 🔎 Key Findings

The experiments provide several important observations:

1. Student dropout prediction is affected by multiple academic, financial, demographic, and behavioral factors.
2. Academic performance indicators, including GPA, Semester GPA, and CGPA, show negative relationships with dropout in the dataset.
3. Stress Index shows a positive relationship with dropout.
4. Class imbalance makes Recall and F1-Score particularly important.
5. Logistic Regression provides a strong balance between Dropout Recall, F1-Score, and ROC-AUC.
6. Random Forest provides useful feature importance information.
7. Higher accuracy does not necessarily mean better dropout identification, as demonstrated by KNN.

## ⚠️ Limitations

- The dataset is synthetic and may not represent all real-world student behaviors.
- Predictions depend on the quality and availability of input data.
- The models may not generalize equally well across different educational institutions.
- False positive predictions may result in unnecessary follow-up interventions.
- Some important factors affecting student dropout may not be included in the dataset.
- Model performance should be validated using real institutional data before practical deployment.

## 🔮 Future Enhancements

1. **Real-Time Prediction:** Allow institutions to evaluate student dropout risk using newly available academic records.
2. **Student Risk Dashboard:** Develop an interactive dashboard to display individual and overall dropout risk.
3. **Early Warning Notifications:** Notify academic advisors when students show indicators of potential dropout.
4. **Explainable AI:** Provide understandable explanations for individual predictions.
5. **Real-World Dataset Integration:** Train and validate models using authentic institutional student records.
6. **Model Optimization:** Experiment with additional algorithms and improved hyperparameter tuning.
7. **Probability-Based Risk Levels:** Categorize students into low, medium, and high-risk groups using calibrated prediction probabilities.
8. **Continuous Model Improvement:** Retrain models as additional student data becomes available.

## 📜 Disclaimer

DropoutAlert is an academic machine learning project developed for educational and research purposes.

Its predictions are intended to support academic decision-making and early intervention. They should not be treated as definitive judgments about individual students or used as the sole basis for academic decisions.

Student data must be handled responsibly, with appropriate privacy protections and institutional oversight.

## 👩‍💻 Contributors

### 1. Eruj Kashif
Software Engineering Undergraduate  
GitHub: [@ErujKashif](https://github.com/ErujKashif)

### 2. Saad Nafees
Software Engineering Undergraduate  
GitHub: [@SaadNafees007](https://github.com/SaadNafees007)

---

⭐ If you find this project interesting, consider giving the repository a star!
