import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer, OneHotEncoder, OrdinalEncoder

DATA_PATH = os.path.join("data", "student_dropout_dataset_v3.csv")
PLOTS_DIR = os.path.join("outputs", "plots")


def load_and_clean_data(filepath: str = DATA_PATH) -> pd.DataFrame:
    """Loads raw CSV, drops identifiers/duplicates, enforces domain bounds, and engineers features."""
    df = pd.read_csv(filepath)

    # 1. Drop non-predictive identifier & remove exact duplicate student profiles
    df = df.drop(columns=["Student_ID"]).drop_duplicates().reset_index(drop=True)

    # 2. Clean whitespace & standardize binary flags
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].str.strip() #" Yes " → "Yes"

    for col in ["Internet_Access", "Part_Time_Job", "Scholarship"]:
        if df[col].dtype == bool:
            df[col] = df[col].map({True: "Yes", False: "No"})

    # 3. Domain sanity clipping (guard against synthetic out-of-bounds noise)
    df["Attendance_Rate"] = df["Attendance_Rate"].clip(0.0, 100.0)
    df["Stress_Index"] = df["Stress_Index"].clip(1.0, 10.0)
    for gpa_col in ["GPA", "Semester_GPA", "CGPA"]:
        df[gpa_col] = df[gpa_col].clip(0.0, 4.0)

    # 4. Domain-driven feature engineering
    df["GPA_Trend"] = df["Semester_GPA"] - df["CGPA"]
    df["Academic_Engagement"] = (df["Attendance_Rate"] / 100.0) * df["Study_Hours_per_Day"]
    df["Stress_Delay_Interaction"] = df["Stress_Index"] * (df["Assignment_Delay_Days"] + 1) # +1, if multiply with 0, not becomes 0

    # 5. Drop Semester_GPA (r = 0.9992 with CGPA) after extracting GPA_Trend
    df = df.drop(columns=["Semester_GPA"])

    return df


def get_train_test_data(filepath: str = DATA_PATH):
    """Returns stratified 70/30 train-test splits (Proposal Section 4.8)."""
    df = load_and_clean_data(filepath)
    X = df.drop(columns=["Dropout"])
    y = df["Dropout"].astype(int)

    return train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)


def build_preprocessor() -> ColumnTransformer:
    """Constructs leak-free ColumnTransformer fitted strictly on training folds."""
    skewed_num = ["Family_Income"]
    standard_num = [
        "Age", "Study_Hours_per_Day", "Attendance_Rate",
        "Assignment_Delay_Days", "Travel_Time_Minutes",
        "Stress_Index", "GPA", "CGPA",
        "GPA_Trend", "Academic_Engagement", "Stress_Delay_Interaction"
    ]
    binary_cols = ["Gender", "Internet_Access", "Part_Time_Job", "Scholarship"]
    nominal_cols = ["Department"]
    ordinal_cols = ["Semester", "Parental_Education"]

    income_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("yeo_johnson", PowerTransformer(method="yeo-johnson")),
        ("scaler", StandardScaler())
    ])

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    bin_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(categories=[
            ["Female", "Male"],
            ["No", "Yes"],
            ["No", "Yes"],
            ["No", "Yes"]
        ]))
    ])

    nom_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"))
        #- drop="first" avoids redundant columns.
        #- handle_unknown="ignore" handles previously unseen categories.
    ])

    # Explicit hierarchy prevents alphabetical misordering (High School < Bachelor < Master < PhD)
    ord_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(categories=[
            ["Year 1", "Year 2", "Year 3", "Year 4"],
            ["High School", "Bachelor", "Master", "PhD"]
        ]))
    ])

    return ColumnTransformer(transformers=[
        ("income", income_pipe, skewed_num),
        ("num", num_pipe, standard_num),
        ("bin", bin_pipe, binary_cols),
        ("nom", nom_pipe, nominal_cols),
        ("ord", ord_pipe, ordinal_cols)
    ])


def generate_eda_plots(filepath: str = DATA_PATH):
    """Generates target distribution, correlation heatmap, and class-wise boxplots."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    df = load_and_clean_data(filepath)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

    # 1. Target Distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="Dropout", palette=["#2b5c8f", "#d95f02"])
    plt.title("Target Class Distribution (0 = Retained, 1 = Dropout)")
    plt.xticks([0, 1], ["Retained (0)", "Dropout (1)"])
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())} ({p.get_height()/len(df)*100:.1f}%)",
                    (p.get_x() + p.get_width() / 2., p.get_height()), #at the center above the bar
                    ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "1_target_distribution.png"), dpi=300)
    plt.close()

    # 2. Correlation Heatmap
    plt.figure(figsize=(11, 8))
    sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap of Cleaned Numerical Features")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "2_correlation_heatmap.png"), dpi=300)
    plt.close()

    # 3. Attribute Comparison Across Classes (Proposal Section 7)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(data=df, x="Dropout", y="CGPA", ax=axes[0], palette=["#2b5c8f", "#d95f02"])
    axes[0].set_title("CGPA Distribution by Dropout Status")
    axes[0].set_xticklabels(["Retained (0)", "Dropout (1)"])

    sns.boxplot(data=df, x="Dropout", y="Stress_Index", ax=axes[1], palette=["#2b5c8f", "#d95f02"])
    axes[1].set_title("Stress Index Distribution by Dropout Status")
    axes[1].set_xticklabels(["Retained (0)", "Dropout (1)"])
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "3_class_attribute_comparison.png"), dpi=300)
    plt.close()