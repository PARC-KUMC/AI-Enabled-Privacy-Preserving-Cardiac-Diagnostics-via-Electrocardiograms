"""
XGBoost Classifier for VAE Embeddings
This script trains an XGBoost classifier on VAE latent embeddings to predict sex/gender.
Used to evaluate whether the VAE successfully removed gender information from embeddings.
"""

import xgboost as xgb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_curve,
    roc_auc_score,
    confusion_matrix
)


def load_embeddings(train_path, test_path):
    """
    Load training and testing embeddings from CSV files.

    Args:
        train_path: Path to training embeddings CSV
        test_path: Path to testing embeddings CSV

    Returns:
        X_train, y_train, X_test, y_test
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Remove rows with missing target values if needed
    # train_df = train_df[train_df['sex'].notna()]
    # test_df = test_df[test_df['sex'].notna()]

    # Extract features (first 30 columns assumed to be latent dimensions)
    X_train = train_df.iloc[:, 0:30]
    y_train = train_df['sex']

    X_test = test_df.iloc[:, 0:30]
    y_test = test_df['sex']

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Feature dimensions: {X_train.shape[1]}")

    return X_train, y_train, X_test, y_test


def train_xgboost_classifier(X_train, y_train, params=None):
    """
    Train XGBoost classifier on embeddings.

    Args:
        X_train: Training features
        y_train: Training labels
        params: Optional dict of XGBoost parameters

    Returns:
        Trained XGBoost model
    """
    if params is None:
        params = {
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'random_state': 42
        }

    print("Training XGBoost classifier...")
    xgb_model = xgb.XGBClassifier(**params)
    xgb_model.fit(X_train, y_train)
    print("Training complete!")

    return xgb_model


def evaluate_classifier(model, X_test, y_test, plot=True):
    """
    Evaluate classifier performance with multiple metrics.

    Args:
        model: Trained classifier
        X_test: Test features
        y_test: Test labels
        plot: Whether to plot ROC curve

    Returns:
        Dictionary of evaluation metrics
    """
    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_prob)

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"ROC AUC: {auc_score:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Plot ROC curve
    if plot:
        plot_roc_curve(y_test, y_prob, auc_score)

    return {
        'accuracy': accuracy,
        'auc': auc_score,
        'y_pred': y_pred,
        'y_prob': y_prob
    }


def plot_roc_curve(y_test, y_prob, auc_score):
    """
    Plot ROC curve for classifier.

    Args:
        y_test: True labels
        y_prob: Predicted probabilities
        auc_score: AUC score
    """
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, marker='.', label=f'XGBoost (AUC = {auc_score:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier (AUC = 0.500)')

    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Sex Classification from VAE Embeddings', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model, feature_names=None, top_n=20):
    """
    Plot feature importance from XGBoost model.

    Args:
        model: Trained XGBoost model
        feature_names: List of feature names (optional)
        top_n: Number of top features to display
    """
    importance = model.feature_importances_

    if feature_names is None:
        feature_names = [f'Latent_{i}' for i in range(len(importance))]

    # Sort by importance
    indices = np.argsort(importance)[::-1][:top_n]

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(indices)), importance[indices])
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.xlabel('Latent Dimension', fontsize=12)
    plt.ylabel('Importance', fontsize=12)
    plt.title(f'Top {top_n} Feature Importances for Sex Classification', fontsize=14)
    plt.tight_layout()
    plt.show()



def main():
    """
    Main execution function.
    """
    # Configuration
    TRAIN_EMBEDDINGS_PATH = 'train_embeddings.csv'
    TEST_EMBEDDINGS_PATH = 'test_embeddings.csv'

    # Load data
    print("Loading embeddings...")
    X_train, y_train, X_test, y_test = load_embeddings(
        TRAIN_EMBEDDINGS_PATH,
        TEST_EMBEDDINGS_PATH
    )

    # Train classifier
    xgb_model = train_xgboost_classifier(X_train, y_train)

    # Evaluate
    results = evaluate_classifier(xgb_model, X_test, y_test, plot=True)

    # Feature importance
    plot_feature_importance(xgb_model)


    # Optional: Compare multiple configurations
    # compare_results = compare_multiple_models(X_train, y_train, X_test, y_test)

    return xgb_model, results


def load_from_dataframes(train_df, test_df, n_latent_dims=30):
    """
    Alternative loading function if you already have DataFrames in memory.

    Args:
        train_df: Training DataFrame with embeddings and labels
        test_df: Testing DataFrame with embeddings and labels
        n_latent_dims: Number of latent dimensions to use

    Returns:
        X_train, y_train, X_test, y_test
    """
    X_train = train_df.iloc[:, 0:n_latent_dims]
    y_train = train_df['sex']

    X_test = test_df.iloc[:, 0:n_latent_dims]
    y_test = test_df['sex']

    return X_train, y_train, X_test, y_test


if __name__ == '__main__':
    # Option 1: Load from files
    main()
