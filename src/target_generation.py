def create_forward_returns(
    data,
    horizon=5
):

    forward_returns = (
        data.mean(axis=1)
        .pct_change(horizon)
        .shift(-horizon)
    )

    return forward_returns