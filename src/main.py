from data_loader import (
    download_market_data
)

from feature_engineering import (
    create_features
)

from target_generation import (
    create_forward_returns
)

from model_training import (
    train_model
)

from evaluation import (
    calculate_information_coefficient
)

from backtester import (
    backtest_predictions
)

from visualization import (
    plot_feature_importance,
    plot_prediction_distribution,
    plot_equity_curve
)


def main():

    tickers = [
        "AAPL",
        "MSFT",
        "NVDA",
        "META",
        "AMZN",
        "GOOGL",
        "AMD",
        "TSLA"
    ]

    print(
        "\nDownloading market data..."
    )

    data = download_market_data(
        tickers,
        "2018-01-01",
        "2025-01-01"
    )

    print(
        "Engineering alpha features..."
    )

    features = create_features(
        data
    )

    print(
        "Generating forward returns..."
    )

    targets = (
        create_forward_returns(
            data
        )
    )

    print(
        "Training machine learning model..."
    )

    (
        model,
        X_test,
        y_test,
        predictions,
        mse,
        r2
    ) = train_model(
        features,
        targets
    )

    print("\n==========")
    print("MODEL PERFORMANCE")
    print("==========")

    print(
        f"\nMean Squared Error: {mse:.6f}"
    )

    print(
        f"R² Score: {r2:.4f}"
    )

    ic = (
        calculate_information_coefficient(
            y_test,
            predictions
        )
    )

    print(
        f"\nInformation Coefficient: {ic:.4f}"
    )

    (
        cumulative_returns,
        sharpe_ratio
    ) = backtest_predictions(
        predictions,
        y_test.values
    )

    print(
        f"\nStrategy Sharpe Ratio: {sharpe_ratio:.2f}"
    )

    print(
        "\nGenerating visualizations..."
    )

    plot_feature_importance(
        model,
        X_test.columns
    )

    plot_prediction_distribution(
        predictions
    )

    plot_equity_curve(
        cumulative_returns
    )

    print(
        "\nMachine Learning Alpha Research Complete."
    )


if __name__ == "__main__":
    main()