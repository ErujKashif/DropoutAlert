import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing import generate_eda_plots
from src import (
    train_logistic_regression,
    train_decision_tree,
    train_random_forest,
    train_knn,
    train_svm
)
from src.utils import RESULTS_CSV, PLOTS_DIR


def main():
    print("Step 1: Generating EDA Visualizations...")
    generate_eda_plots()

    print("\nStep 2: Training & Tuning All 5 Classification Models...")
    train_logistic_regression.train()
    train_decision_tree.train()
    train_random_forest.train()
    train_knn.train()
    train_svm.train()

    # Load sorted comparison table
    results_df = pd.read_csv(RESULTS_CSV).sort_values(by="Dropout_F1", ascending=False)
    print("\n=== FINAL MODEL COMPARISON TABLE ===")
    print(results_df.drop(columns=["Best_Params"]).to_string(index=False))

    # Plot final grouped bar comparison
    melted = results_df.melt(
        id_vars="Model",
        value_vars=["Test_Accuracy", "Dropout_Precision", "Dropout_Recall", "Dropout_F1"],
        var_name="Metric", value_name="Score"
    )
    plt.figure(figsize=(10, 5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="viridis")
    plt.title("Classification Performance Comparison Across All 5 Models")
    plt.ylim(0, 1.05)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "5_model_comparison_chart.png"), dpi=300)
    plt.close()

    winner = results_df.iloc[0]["Model"]
    print(f"\nRecommended Final Model (Highest Dropout F1-Score): {winner}")


if __name__ == "__main__":
    main()