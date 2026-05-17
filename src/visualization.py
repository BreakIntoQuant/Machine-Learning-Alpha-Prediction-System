import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_feature_importance(
    model,
    feature_names
):

    importance = pd.Series(
        model.feature_importances_,
        index=feature_names
    )

    importance = (
        importance.sort_values(
            ascending=False
        )
    )

    plt.figure(figsize=(12, 6))

    importance.plot(kind='bar')

    plt.title(
        'Feature Importance'
    )

    plt.savefig(
        'charts/feature_importance.png'
    )

    print(
        "Feature importance chart saved."
    )


def plot_prediction_distribution(
    predictions
):

    plt.figure(figsize=(10, 6))

    sns.histplot(
        predictions,
        bins=50,
        kde=True
    )

    plt.title(
        'Prediction Distribution'
    )

    plt.savefig(
        'charts/prediction_distribution.png'
    )

    print(
        "Prediction distribution saved."
    )


def plot_equity_curve(
    cumulative_returns
):

    plt.figure(figsize=(14, 7))

    plt.plot(
        cumulative_returns
    )

    plt.title(
        'ML Alpha Strategy Equity Curve'
    )

    plt.grid(True)

    plt.savefig(
        'charts/equity_curve.png'
    )

    print(
        "Equity curve saved."
    )