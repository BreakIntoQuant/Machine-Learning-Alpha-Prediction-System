import pandas as pd
import numpy as np


def backtest_predictions(
    predictions,
    actual_returns
):

    strategy_returns = np.where(
        predictions > 0,
        actual_returns,
        -actual_returns
    )

    cumulative_returns = (
        1 + pd.Series(
            strategy_returns
        )
    ).cumprod()

    sharpe_ratio = (
        np.mean(strategy_returns)
        / np.std(strategy_returns)
    ) * np.sqrt(252)

    return (
        cumulative_returns,
        sharpe_ratio
    )