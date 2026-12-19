"""Recurrent forecasting models (LSTM / GRU) for the day-ahead load task.

All models are direct multi-output forecasters: they read one standardized
168-hour load window and predict the 24 standardized hourly values of day D
jointly (one sequence-to-vector forward pass). The hidden-state size H_hidden
is a design choice of the recurrent layer and is unrelated to the forecast
horizon H_forecast = 24; the Dense(24) output head fixes the forecast length.

Two input variants are provided:
    - load only: [N, 168, 1] -> recurrent layer -> Dense(24)
    - load + calendar: [N, 168, 1] and [N, 13] calendar features of day D ->
      recurrent layer -> concatenate last state with calendar -> Dense(32, relu)
      -> Dense(24)

Keras 3 is used with the PyTorch backend. Set KERAS_BACKEND=torch before
importing keras (the notebook does this in its first code cell). We force CPU
with KERAS_TORCH_DEVICE=cpu because Keras would otherwise pick the Mac MPS
device. The recurrent layers are the standard Keras layers
keras.layers.LSTM(hidden) and keras.layers.GRU(hidden) with default arguments.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")
# CPU only: Keras 3 on macOS would otherwise pick the MPS device when available.
os.environ.setdefault("KERAS_TORCH_DEVICE", "cpu")

import time

import numpy as np
import keras
import torch

from features import HORIZON, LOOKBACK

HIDDEN_SIZES = (32, 64)
CALENDAR_DIM = 13
HEAD_UNITS = 32
SEEDS = (11, 22, 33)


def chronological_inner_split(n_samples, val_fraction=0.2):
    """Split training days chronologically into inner-train and inner-validation.

    The last `val_fraction` of the training samples (chronologically) is kept
    as inner-validation for EarlyStopping; the 2019 validation partition is
    never used for stopping or weight restoration.

    Returns
    -------
    inner_train_idx, inner_val_idx : numpy.ndarray of int
        Positional indices into the training partition (first part / last part).
    """
    n_samples = int(n_samples)
    if n_samples < 5:
        raise ValueError("need at least 5 training samples for an inner split")
    n_val = int(round(n_samples * val_fraction))
    if n_val < 1 or n_val >= n_samples:
        raise ValueError("inner validation split leaves an empty part")
    n_fit = n_samples - n_val
    inner_train_idx = np.arange(0, n_fit, dtype=int)
    inner_val_idx = np.arange(n_fit, n_samples, dtype=int)
    return inner_train_idx, inner_val_idx


def build_forecaster(
    cell_type,
    hidden,
    use_calendar=False,
    lookback=LOOKBACK,
    horizon=HORIZON,
    calendar_dim=CALENDAR_DIM,
    head_units=HEAD_UNITS,
    learning_rate=1e-3,
    clipnorm=1.0,
):
    """Build and compile one direct multi-output LSTM or GRU forecaster.

    Parameters
    ----------
    cell_type : {"LSTM", "GRU"}
        Recurrent layer type: standard keras.layers.LSTM or keras.layers.GRU.
    hidden : int
        Number of recurrent units (H_hidden), not the forecast horizon.
    use_calendar : bool
        If False, load-only model: load -> recurrent -> Dense(24).
        If True, the last recurrent state is concatenated with the 13 calendar
        features of day D, then Dense(32, relu) -> Dense(24).
    lookback, horizon : int
        Input sequence length (168) and forecast horizon (24).
    calendar_dim : int
        Number of calendar features (13).
    head_units : int
        Width of the ReLU fusion layer in the calendar variants (32).
    learning_rate : float
        Adam learning rate (1e-3).
    clipnorm : float
        Gradient clipping norm (1.0) applied by the optimizer.

    Returns
    -------
    keras.Model
        Compiled with Adam, MSE loss; inputs are named "load" and, when
        use_calendar is True, "calendar".
    """
    if cell_type == "LSTM":
        cell_class = keras.layers.LSTM
    elif cell_type == "GRU":
        cell_class = keras.layers.GRU
    else:
        raise ValueError("cell_type must be 'LSTM' or 'GRU'")

    load_input = keras.Input(shape=(lookback, 1), name="load")
    state = cell_class(hidden, name=f"{cell_type.lower()}_layer")(load_input)

    if use_calendar:
        calendar_input = keras.Input(shape=(calendar_dim,), name="calendar")
        combined = keras.layers.Concatenate()([state, calendar_input])
        combined = keras.layers.Dense(head_units, activation="relu")(combined)
        output = keras.layers.Dense(horizon)(combined)
        inputs = [load_input, calendar_input]
    else:
        output = keras.layers.Dense(horizon)(state)
        inputs = load_input

    model = keras.Model(inputs=inputs, outputs=output)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=clipnorm),
        loss="mse",
    )
    return model


def train_forecaster_job(job):
    """Train one (cell_type, hidden, use_calendar, seed) job in a worker process.

    The job dictionary contains the standardized inner-train and inner-validation
    arrays (calendar arrays are only used when use_calendar is True), the 2019
    validation arrays (standardized load windows + calendar) for scoring after
    training, and the training scaler mean/std for inverse transformation.

    EarlyStopping monitors the inner-validation MSE loss (last 20% of training
    days), never the 2019 validation partition; the 2019 predictions are only
    produced after training with the restored best weights.

    Returns a dictionary with parameter count, loss curves, validation
    predictions in MW, epochs run and wall-clock training time.
    """
    # One CPU thread per worker process: jobs run in parallel processes, so
    # thread-level parallelism inside a worker would only cause contention.
    torch.set_num_threads(1)

    seed = int(job["seed"])
    keras.utils.set_random_seed(seed)
    keras.backend.clear_session()

    use_calendar = bool(job["use_calendar"])
    model = build_forecaster(
        cell_type=job["cell_type"],
        hidden=int(job["hidden"]),
        use_calendar=use_calendar,
    )

    if use_calendar:
        x_inner_train = [job["X_inner_train"], job["C_inner_train"]]
        x_inner_val = [job["X_inner_val"], job["C_inner_val"]]
        x_val_2019 = [job["X_val_2019"], job["C_val_2019"]]
    else:
        x_inner_train = job["X_inner_train"]
        x_inner_val = job["X_inner_val"]
        x_val_2019 = job["X_val_2019"]

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=int(job.get("patience", 10)),
        restore_best_weights=True,
    )

    t0 = time.perf_counter()
    history = model.fit(
        x_inner_train,
        job["Y_inner_train"],
        validation_data=(x_inner_val, job["Y_inner_val"]),
        epochs=int(job.get("max_epochs", 150)),
        batch_size=int(job.get("batch_size", 32)),
        callbacks=[early_stop],
        verbose=0,
    )
    elapsed_s = time.perf_counter() - t0

    # 2019 validation predictions are made only after training/early stopping,
    # using the restored best weights. Inverse-transform back to MW.
    pred_scaled = model.predict(x_val_2019, verbose=0)
    pred_mw = np.asarray(pred_scaled, dtype=float) * float(job["scaler_std"]) + float(
        job["scaler_mean"]
    )

    loss_curve = [float(v) for v in history.history["loss"]]
    val_loss_curve = [float(v) for v in history.history["val_loss"]]
    return {
        "model": job["model"],
        "cell_type": job["cell_type"],
        "hidden": int(job["hidden"]),
        "use_calendar": use_calendar,
        "seed": seed,
        "n_params": int(model.count_params()),
        "loss": loss_curve,
        "val_loss": val_loss_curve,
        "epochs_run": len(loss_curve),
        "best_epoch": int(np.argmin(val_loss_curve) + 1),
        "elapsed_s": float(elapsed_s),
        "pred_val_mw": pred_mw,
    }
