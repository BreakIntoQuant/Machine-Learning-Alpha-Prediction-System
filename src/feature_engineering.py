import pandas as pd
import numpy as np


def create_features(data):

    features = pd.DataFrame()

    returns = data.pct_change()

    features['Returns_5D'] = (
        returns.mean(axis=1)
        .rolling(5)
        .mean()
    )

    features['Returns_20D'] = (
        returns.mean(axis=1)
        .rolling(20)
        .mean()
    )

    features['Volatility_20D'] = (
        returns.mean(axis=1)
        .rolling(20)
        .std()
    )

    features['Momentum_50D'] = (
        data.mean(axis=1)
        / data.mean(axis=1)
        .rolling(50)
        .mean()
    )

    features['Momentum_200D'] = (
        data.mean(axis=1)
        / data.mean(axis=1)
        .rolling(200)
        .mean()
    )

    features['Drawdown'] = (
        data.mean(axis=1)
        / data.mean(axis=1)
        .cummax()
        - 1
    )

    features['RSI'] = (
        calculate_rsi(
            data.mean(axis=1)
        )
    )

    features = features.dropna()

    return features


def calculate_rsi(
    prices,
    period=14
):

    delta = prices.diff()

    gain = (
        delta.where(delta > 0, 0)
        .rolling(period)
        .mean()
    )

    loss = (
        -delta.where(delta < 0, 0)
        .rolling(period)
        .mean()
    )

    rs = gain / loss

    rsi = (
        100
        - (100 / (1 + rs))
    )

    return rsi