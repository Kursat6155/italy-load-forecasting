"""Convolutional forecasting models (CNN / causal dilated TCN-like) for the
day-ahead load task.

All models are direct multi-output forecasters: they read one standardized
168-hour load window [N, 168, 1] and predict the 24 standardized hourly values
of day D jointly. Every layer is a standard Keras layer
(keras.layers.Conv1D, Add, MaxPooling1D, GlobalAveragePooling1D, Lambda,
Concatenate, Dense); there are no custom layers.

Four configurations are provided:
    - plain_cnn_load: two Conv1D(32, K=5, causal, relu) -> MaxPooling1D(2) ->
      GlobalAveragePooling1D -> Dense(24) (load only).
    - tcn_k3_calendar: causal dilated stack Conv1D(32, K=3, relu) with
      dilations 1,2,4,8,16,32,64 and residual Add where shapes match ->
      last time step -> concatenate 13 calendar features of day D ->
      Dense(32, relu) -> Dense(24).
    - tcn_k3_load: same causal dilated stack without calendar ->
      Dense(24).
    - tcn_k2_calendar: seasonal WaveNet-style variant of the dilated stack
      with kernel K=2 and dilations 1,2,4,...,128 (receptive field 256 h,
      covering at least the 168 h weekly window), same calendar fusion head.

All convolutions use padding="causal" and stride 1, so every feature-map
position t only depends on input hours <= t (past and current within the
window). The whole 168-hour window is observed before the 00:00 origin of day
D; causal padding fixes the meaning of each feature-map position and makes
the same stack reusable for streaming updates later.

Keras 3 is used with the PyTorch backend. KERAS_BACKEND=torch is set before
importing keras (the notebook does this in its first code cell). CPU is forced
with KERAS_TORCH_DEVICE=cpu because Keras would otherwise pick the Mac MPS
device.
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

CALENDAR_DIM = 13
HEAD_UNITS = 32
SEEDS = (11, 22, 33)

# Serial Conv1D layers of each backbone as (kernel_size, dilation_rate) pairs.
# Stride is 1 for every convolution, so the slide formula RF = 1 + sum_l
# (K_l - 1) * d_l applies to these lists.
ARCHITECTURE_LAYERS = {
    "plain_cnn_load": [(5, 1), (5, 1)],
    "tcn_k3_calendar": [(3, d) for d in (1, 2, 4, 8, 16, 32, 64)],
    "tcn_k3_load": [(3, d) for d in (1, 2, 4, 8, 16, 32, 64)],
    "tcn_k2_calendar": [(2, d) for d in (1, 2, 4, 8, 16, 32, 64, 128)],
}

# Configuration dictionary for the 4 architectures (2 load-only/calendar
# variants of the dilated stack, plus plain CNN and seasonal K=2 variant).
ARCHITECTURES = [
    {"model": "plain_cnn_load", "kind": "plain", "kernel": 5, "use_calendar": False},
    {"model": "tcn_k3_calendar", "kind": "tcn", "kernel": 3, "use_calendar": True},
    {"model": "tcn_k3_load", "kind": "tcn", "kernel": 3, "use_calendar": False},
    {"model": "tcn_k2_calendar", "kind": "tcn", "kernel": 2, "use_calendar": True},
]


def receptive_field(layers):
    """Receptive field of a stride-1 stack of Conv1D layers.

    Uses the Lecture 5 slide formula
        RF = 1 + sum_l (K_l - 1) * d_l
    where layers is an iterable of (kernel_size, dilation_rate) pairs, one
    pair per serial convolution. Count each convolution layer in the stack;
    residual Add, Concatenate, Lambda and Dense layers add no temporal span.
    The result is in input hours (one input step = one hour).
    """
    rf = 1
    for kernel, dilation in layers:
        rf += (int(kernel) - 1) * int(dilation)
    return int(rf)


def _build_plain_cnn(load_input, horizon, filters=32, kernel_size=5):
    """Plain causal CNN: 2x Conv1D(32, K=5) -> MaxPool(2) -> GAP -> Dense(24)."""
    x = keras.layers.Conv1D(
        filters, kernel_size, padding="causal", activation="relu", name="conv1"
    )(load_input)  # [N, 168, 32]
    x = keras.layers.Conv1D(
        filters, kernel_size, padding="causal", activation="relu", name="conv2"
    )(x)  # [N, 168, 32]
    x = keras.layers.MaxPooling1D(pool_size=2, name="maxpool1")(x)  # [N, 84, 32]
    x = keras.layers.GlobalAveragePooling1D(name="gap")(x)  # [N, 32]
    return keras.layers.Dense(horizon, name="forecast")(x)  # [N, 24]


def _build_dilated_stack(load_input, kernel_size, dilations, filters=32):
    """Causal dilated stack with residual Add where shapes match.

    The first Conv1D maps 1 input channel to 32 channels, so shapes do not
    match its input and no residual Add is used there. Every later Conv1D has
    32 input and 32 output channels and keeps length 168 (causal padding,
    stride 1), so its input and output shapes match and a residual Add
    `z_new = z + relu(Conv1D(z))` is used.
    """
    x = None
    for layer_index, dilation in enumerate(dilations):
        name = f"dilated_d{dilation}"
        conv = keras.layers.Conv1D(
            filters,
            kernel_size,
            padding="causal",
            dilation_rate=int(dilation),
            activation="relu",
            name=name,
        )
        if x is None:
            x = conv(load_input)
        else:
            transformed = conv(x)
            x = keras.layers.Add(name=f"residual_d{dilation}")([x, transformed])
    return x  # [N, 168, 32]


def build_forecaster(
    model_name,
    lookback=LOOKBACK,
    horizon=HORIZON,
    calendar_dim=CALENDAR_DIM,
    head_units=HEAD_UNITS,
    learning_rate=1e-3,
    clipnorm=1.0,
):
    """Build and compile one direct multi-output convolutional forecaster.

    Parameters
    ----------
    model_name : {"plain_cnn_load", "tcn_k3_calendar", "tcn_k3_load",
                  "tcn_k2_calendar"}
        Architecture key from ARCHITECTURES.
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
        Compiled with Adam, MSE loss; inputs are named "load" and, when the
        architecture uses calendar features, "calendar".
    """
    spec = next((a for a in ARCHITECTURES if a["model"] == model_name), None)
    if spec is None:
        raise ValueError(f"unknown model_name: {model_name!r}")

    load_input = keras.Input(shape=(lookback, 1), name="load")

    if spec["kind"] == "plain":
        output = _build_plain_cnn(
            load_input, horizon=horizon, kernel_size=int(spec["kernel"])
        )
        inputs = load_input
    elif spec["kind"] == "tcn":
        dilations = [
            int(d) for k, d in ARCHITECTURE_LAYERS[model_name] if int(k) == int(spec["kernel"])
        ]
        x = _build_dilated_stack(
            load_input, kernel_size=int(spec["kernel"]), dilations=dilations
        )
        # Last temporal position of the causal feature map: [N, 168, 32] ->
        # [N, 32]. Position 167 summarizes the history up to 23:00 of day D-1.
        state = keras.layers.Lambda(lambda z: z[:, -1, :], name="last_step")(x)

        if spec["use_calendar"]:
            calendar_input = keras.Input(shape=(calendar_dim,), name="calendar")
            combined = keras.layers.Concatenate(name="concat_calendar")(
                [state, calendar_input]
            )
            combined = keras.layers.Dense(
                head_units, activation="relu", name="fusion_dense"
            )(combined)
            output = keras.layers.Dense(horizon, name="forecast")(combined)
            inputs = [load_input, calendar_input]
        else:
            output = keras.layers.Dense(horizon, name="forecast")(state)
            inputs = load_input
    else:
        raise ValueError(f"unknown kind: {spec['kind']!r}")

    model = keras.Model(inputs=inputs, outputs=output, name=model_name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=clipnorm),
        loss="mse",
    )
    return model


def train_cnn_job(job):
    """Train one (model_name, seed) job in a worker process.

    The job dictionary contains the standardized inner-train and inner-validation
    arrays (calendar arrays are only used when the architecture has a calendar
    input), the 2019 validation arrays (standardized load windows + calendar)
    for scoring after training, and the training scaler mean/std for inverse
    transformation.

    EarlyStopping monitors the inner-validation MSE loss (last 20% of training
    days, 2018), never the 2019 validation partition; the 2019 predictions are
    only produced after training with the restored best weights.

    Returns a dictionary with parameter count, loss curves, validation
    predictions in MW, epochs run and wall-clock training time.
    """
    # One CPU thread per worker process: jobs run in parallel processes, so
    # thread-level parallelism inside a worker would only cause contention.
    torch.set_num_threads(1)

    seed = int(job["seed"])
    keras.utils.set_random_seed(seed)
    keras.backend.clear_session()

    model_name = str(job["model"])
    use_calendar = bool(job["use_calendar"])
    model = build_forecaster(model_name=model_name)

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
        "model": model_name,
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
