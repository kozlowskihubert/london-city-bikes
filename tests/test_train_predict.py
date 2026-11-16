import numpy as np
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler

from src import predict, train
from tests.helpers import PRED, SEQ, make_frame, make_loader, make_model


def test_train_model_restores_best_weights(small_windows):
    df = make_frame(60)
    scaler = MinMaxScaler().fit(df.to_numpy())
    train_loader = make_loader(df, scaler, shuffle=True)
    val_loader = make_loader(make_frame(40, seed=1), scaler)

    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)  # large LR -> noisy validation loss
    criterion = torch.nn.MSELoss()

    model, checkpoint = train.train_model(
        train_loader, val_loader, model, criterion, optimizer,
        num_epochs=6, patience=None, log_to_mlflow=False,
    )

    final_val_loss = train.run_epoch(model, val_loader, criterion)["loss"]
    assert final_val_loss == pytest.approx(min(checkpoint["history"]["val_loss"]))
    assert checkpoint["best_val_loss"] == pytest.approx(final_val_loss)


def test_predict_metadata_uses_holiday_column(small_windows):
    df = make_frame(30)
    scaler = MinMaxScaler().fit(df.to_numpy())
    loader = make_loader(df, scaler)

    preds, true_vals, metadata = predict.predict(make_model(), loader, scalers={0: scaler})

    n_samples = 30 - SEQ - PRED + 1
    assert preds.shape == true_vals.shape == (n_samples, PRED, 2)

    # Expected metadata: the future rows of each window, in order
    future_rows = np.concatenate([np.arange(i + SEQ, i + SEQ + PRED) for i in range(n_samples)])
    np.testing.assert_array_equal(metadata["Holiday"], df["holiday"].to_numpy()[future_rows].astype(int))
    np.testing.assert_array_equal(metadata["IsPeak"], df["is_peak"].to_numpy()[future_rows].astype(int))
    np.testing.assert_array_equal(metadata["DayOfWeek"], df["day_of_week"].to_numpy()[future_rows].astype(int))

    # Targets are inverse-transformed back to real ride counts
    np.testing.assert_allclose(true_vals[:, :, 0].ravel(), df["starts"].to_numpy()[future_rows], atol=1e-4)
