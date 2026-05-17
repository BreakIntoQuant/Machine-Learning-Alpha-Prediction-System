import pandas as pd


def calculate_information_coefficient(
    actual_returns,
    predictions
):

    df = pd.DataFrame({
        'Actual': actual_returns,
        'Predicted': predictions
    })

    ic = df.corr().iloc[0, 1]

    return ic