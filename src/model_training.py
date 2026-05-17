from sklearn.ensemble import (
    RandomForestRegressor
)

from sklearn.model_selection import (
    train_test_split
)

from sklearn.metrics import (
    mean_squared_error,
    r2_score
)


def train_model(
    features,
    targets
):

    aligned = (
        features.join(
            targets.rename(
                'Target'
            )
        )
        .dropna()
    )

    X = aligned.drop(
        columns=['Target']
    )

    y = aligned['Target']

    split_index = int(
        len(X) * 0.8
    )

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    model = (
        RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            random_state=42
        )
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    return (
        model,
        X_test,
        y_test,
        predictions,
        mse,
        r2
    )