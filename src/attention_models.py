"""Attention-based forecasting models (raw-token and patch Transformers) for
the day-ahead load task.

All models are direct multi-output forecasters: they read one standardized
168-hour load window [N, 168, 1] and predict the 24 standardized hourly values
of day D jointly. Every layer is a standard Keras layer (Dense, Embedding,
MultiHeadAttention, Add, LayerNormalization, Reshape,
GlobalAveragePooling1D, Concatenate); there are no custom layers and no
private backend APIs.

Three configurations are provided:
    - raw_transformer_calendar: each hour is one token. Dense(32) token
      projection + learned positional embedding Embedding(168, 32) -> one
      Transformer encoder block (MultiHeadAttention 4 heads, key_dim 8,
      residual + LayerNorm, feed-forward Dense(64, relu) -> Dense(32),
      residual + LayerNorm) -> GlobalAveragePooling1D -> concatenate the 13
      calendar features of day D -> Dense(32, relu) -> Dense(24).
    - patch_transformer_calendar: PatchTST-inspired. The 168 hours are split
      into 7 non-overlapping daily patches of 24 hours (Reshape [N, 7, 24]),
      each patch is projected by Dense(32) to d_model = 32, a learned
      positional embedding Embedding(7, 32) is added, then the same encoder
      block and calendar fusion head are used.
    - patch_transformer_load: same patch Transformer without the calendar
      input -> GlobalAveragePooling1D -> Dense(24).

The 168-hour input window is entirely observed before the forecast origin
(00:00 local time of day D), so full (non-causal) self-attention inside the
history window uses no future information relative to the forecast origin;
the split, training-scaler and inner-validation protocol still prevents
leakage of 2019 validation targets and of the 2020 test partition.

Positional information is supplied by a learned Embedding over positions
0..T-1 because self-attention alone is permutation equivariant. Calendar
features are not positional encodings: they are separate known-in-advance
inputs (weekday, holidays, month, bridge day) concatenated to the pooled
representation.

Keras 3 is used with the PyTorch backend (KERAS_BACKEND=torch) on CPU
(KERAS_TORCH_DEVICE=cpu). Each worker calls torch.set_num_threads(1).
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
D_MODEL = 32
NUM_HEADS = 4
KEY_DIM = 8
FF_UNITS = 64
PATCH_SIZE = 24
N_PATCHES = LOOKBACK // PATCH_SIZE  # 7 non-overlapping daily patches
SEEDS = (11, 22, 33)

# Configuration dictionary for the 3 attention architectures.
ARCHITECTURES = [
    {
        "model": "raw_transformer_calendar",
        "kind": "raw",
        "use_calendar": True,
        "description": "168 hourly tokens + learned positional embedding, 1 encoder block, calendar fusion",
    },
    {
        "model": "patch_transformer_calendar",
        "kind": "patch",
        "use_calendar": True,
        "description": "7 daily patches of 24 h + learned positional embedding, 1 encoder block, calendar fusion",
    },
    {
        "model": "patch_transformer_load",
        "kind": "patch",
        "use_calendar": False,
        "description": "7 daily patches of 24 h, 1 encoder block, no calendar",
    },
]


def n_tokens_for(kind):
    """Number of self-attention tokens for a tokenization kind."""
    if kind == "raw":
        return LOOKBACK
    if kind == "patch":
        return N_PATCHES
    raise ValueError(f"unknown kind: {kind!r}")


def positions_array(n_samples, n_tokens):
    """Constant position indices [N, T] (int32) 0..T-1 passed to Embedding."""
    base = np.arange(int(n_tokens), dtype="int32")[None, :]
    return np.broadcast_to(base, (int(n_samples), int(n_tokens))).copy()


def attention_score_counts(n_tokens):
    """Pairwise query-key scores per head (T^2) and for all 4 heads."""
    per_head = int(n_tokens) * int(n_tokens)
    return per_head, per_head * NUM_HEADS


def _build_encoder_block(z, num_heads=NUM_HEADS, key_dim=KEY_DIM,
                         d_model=D_MODEL, ff_units=FF_UNITS):
    """One standard Transformer encoder block on tokens z [N, T, d_model].

    Self-attention mixes information across tokens; the position-wise
    feed-forward network transforms each token independently. Both sublayers
    use a residual Add followed by LayerNormalization (post-norm, as in Lab 6B).
    Returns the encoded tokens [N, T, d_model].
    """
    # The attention scores are requested but ignored in the forecasting model.
    # Calling the layer the same way later in build_inspection_model lets a
    # separate inspection model reuse this exact layer instance (shared
    # weights) and read its [N, num_heads, T, T] score tensor on new inputs.
    attention, _ = keras.layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=key_dim, name="self_attention"
    )(z, z, return_attention_scores=True)
    z1 = keras.layers.LayerNormalization(name="norm_attention")(
        keras.layers.Add(name="residual_attention")([z, attention])
    )
    feed_forward = keras.layers.Dense(
        ff_units, activation="relu", name="ff_expand"
    )(z1)
    feed_forward = keras.layers.Dense(d_model, name="ff_project")(feed_forward)
    z2 = keras.layers.LayerNormalization(name="norm_ff")(
        keras.layers.Add(name="residual_ff")([z1, feed_forward])
    )
    return z2


def build_forecaster(
    model_name,
    lookback=LOOKBACK,
    horizon=HORIZON,
    calendar_dim=CALENDAR_DIM,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    key_dim=KEY_DIM,
    ff_units=FF_UNITS,
    patch_size=PATCH_SIZE,
    head_units=HEAD_UNITS,
    learning_rate=1e-3,
    clipnorm=1.0,
):
    """Build and compile one direct multi-output attention forecaster.

    Parameters
    ----------
    model_name : {"raw_transformer_calendar", "patch_transformer_calendar",
                  "patch_transformer_load"}
        Architecture key from ARCHITECTURES.
    lookback, horizon : int
        Input sequence length (168) and forecast horizon (24).
    calendar_dim : int
        Number of calendar features (13).
    d_model : int
        Token representation size (32); also the output width of attention.
    num_heads, key_dim : int
        MultiHeadAttention heads (4) and per-head query/key dimension (8);
        total attention dimension is num_heads * key_dim = 32 = d_model.
    ff_units : int
        Hidden width of the position-wise feed-forward network (64).
    patch_size : int
        Hours per non-overlapping patch (24) in the patch variants.
    head_units : int
        Width of the ReLU calendar fusion layer (32).
    learning_rate : float
        Adam learning rate (1e-3).
    clipnorm : float
        Gradient clipping norm (1.0) applied by the optimizer.

    Returns
    -------
    keras.Model
        Compiled with Adam, MSE loss. Inputs are named "load", "positions"
        (int32 [N, T] indices 0..T-1 for the learned positional Embedding)
        and, when the architecture uses calendar features, "calendar".
    """
    spec = next((a for a in ARCHITECTURES if a["model"] == model_name), None)
    if spec is None:
        raise ValueError(f"unknown model_name: {model_name!r}")

    kind = spec["kind"]
    n_tokens = n_tokens_for(kind)
    if kind == "patch" and lookback % patch_size != 0:
        raise ValueError("lookback must be divisible by patch_size")

    load_input = keras.Input(shape=(lookback, 1), name="load")
    positions_input = keras.Input(shape=(n_tokens,), dtype="int32", name="positions")

    if kind == "raw":
        # Each hour is a token: [N, 168, 1] -> [N, 168, 32].
        tokens = keras.layers.Dense(d_model, name="token_projection")(load_input)
    else:
        # Group 24 consecutive hours into one daily patch:
        # [N, 168, 1] -> [N, 7, 24] -> Dense projection -> [N, 7, 32].
        patches = keras.layers.Reshape(
            (n_tokens, patch_size), name="daily_patches"
        )(load_input)
        tokens = keras.layers.Dense(d_model, name="patch_projection")(patches)

    # Learned absolute positional embedding: [N, T] int indices -> [N, T, 32].
    positional = keras.layers.Embedding(
        input_dim=n_tokens, output_dim=d_model, name="position_embedding"
    )(positions_input)
    z = keras.layers.Add(name="add_position_embedding")([tokens, positional])

    # One Transformer encoder block.
    z = _build_encoder_block(
        z, num_heads=num_heads, key_dim=key_dim, d_model=d_model, ff_units=ff_units
    )

    # Pool over tokens: [N, T, 32] -> [N, 32].
    pooled = keras.layers.GlobalAveragePooling1D(name="token_pool")(z)

    if spec["use_calendar"]:
        calendar_input = keras.Input(shape=(calendar_dim,), name="calendar")
        combined = keras.layers.Concatenate(name="concat_calendar")(
            [pooled, calendar_input]
        )
        combined = keras.layers.Dense(
            head_units, activation="relu", name="fusion_dense"
        )(combined)
        output = keras.layers.Dense(horizon, name="forecast")(combined)
        inputs = [load_input, positions_input, calendar_input]
    else:
        output = keras.layers.Dense(horizon, name="forecast")(pooled)
        inputs = [load_input, positions_input]

    model = keras.Model(inputs=inputs, outputs=output, name=model_name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=clipnorm),
        loss="mse",
    )
    return model


def build_inspection_model(model, model_name):
    """Separate model that reuses the trained layers and returns attention scores.

    The same layer instances (embedding, projections, self_attention,
    normalization, dense layers) are called on new Input tensors, so all
    weights are shared with `model`; nothing is retrained. The
    MultiHeadAttention layer is called with return_attention_scores=True.

    Returns a keras.Model with outputs [forecast, attention_scores], where
    attention_scores has shape [N, num_heads, T, T] (rows = queries,
    columns = keys/values; each row sums to 1 over the T keys).
    """
    spec = next((a for a in ARCHITECTURES if a["model"] == model_name), None)
    if spec is None:
        raise ValueError(f"unknown model_name: {model_name!r}")
    kind = spec["kind"]
    n_tokens = n_tokens_for(kind)

    load_input = keras.Input(shape=(LOOKBACK, 1), name="load")
    positions_input = keras.Input(shape=(n_tokens,), dtype="int32", name="positions")

    if kind == "raw":
        tokens = model.get_layer("token_projection")(load_input)
    else:
        patches = model.get_layer("daily_patches")(load_input)
        tokens = model.get_layer("patch_projection")(patches)

    positional = model.get_layer("position_embedding")(positions_input)
    z = model.get_layer("add_position_embedding")([tokens, positional])

    attention, scores = model.get_layer("self_attention")(
        z, z, return_attention_scores=True
    )
    z1 = model.get_layer("norm_attention")(
        model.get_layer("residual_attention")([z, attention])
    )
    feed_forward = model.get_layer("ff_expand")(z1)
    feed_forward = model.get_layer("ff_project")(feed_forward)
    z2 = model.get_layer("norm_ff")(
        model.get_layer("residual_ff")([z1, feed_forward])
    )
    pooled = model.get_layer("token_pool")(z2)

    if spec["use_calendar"]:
        calendar_input = keras.Input(shape=(CALENDAR_DIM,), name="calendar")
        combined = model.get_layer("concat_calendar")([pooled, calendar_input])
        combined = model.get_layer("fusion_dense")(combined)
        forecast = model.get_layer("forecast")(combined)
        inputs = [load_input, positions_input, calendar_input]
    else:
        forecast = model.get_layer("forecast")(pooled)
        inputs = [load_input, positions_input]

    return keras.Model(
        inputs=inputs,
        outputs=[forecast, scores],
        name=f"{model_name}_inspection",
    )


def train_attention_job(job):
    """Train one (model_name, seed) job in a worker process.

    Mirrors the RNN/CNN job pattern: standardized inner-train and
    inner-validation arrays, 2019 validation arrays (scored only after
    training with restored best weights), training scaler mean/std, early
    stopping on inner-validation MSE (2018 part of training), never 2019.
    Returns parameter count, loss curves, validation predictions in MW on
    both the 2018 inner-validation set and the 2019 validation partition,
    epochs run, wall-clock seconds and the best-weight arrays (so the
    notebook can rebuild the exact trained model for attention inspection).
    """
    torch.set_num_threads(1)

    seed = int(job["seed"])
    keras.utils.set_random_seed(seed)
    keras.backend.clear_session()

    model_name = str(job["model"])
    spec = next(a for a in ARCHITECTURES if a["model"] == model_name)
    use_calendar = bool(spec["use_calendar"])
    kind = spec["kind"]
    n_tokens = n_tokens_for(kind)
    model = build_forecaster(model_name=model_name)

    pos_inner_train = positions_array(len(job["X_inner_train"]), n_tokens)
    pos_inner_val = positions_array(len(job["X_inner_val"]), n_tokens)
    pos_val_2019 = positions_array(len(job["X_val_2019"]), n_tokens)

    if use_calendar:
        x_inner_train = [job["X_inner_train"], pos_inner_train, job["C_inner_train"]]
        x_inner_val = [job["X_inner_val"], pos_inner_val, job["C_inner_val"]]
        x_val_2019 = [job["X_val_2019"], pos_val_2019, job["C_val_2019"]]
    else:
        x_inner_train = [job["X_inner_train"], pos_inner_train]
        x_inner_val = [job["X_inner_val"], pos_inner_val]
        x_val_2019 = [job["X_val_2019"], pos_val_2019]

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

    mean = float(job["scaler_mean"])
    std = float(job["scaler_std"])

    # 2019 validation predictions only after training/early stopping.
    pred_scaled = model.predict(x_val_2019, verbose=0)
    pred_mw = np.asarray(pred_scaled, dtype=float) * std + mean

    # 2018 inner-validation predictions (used for empirical residual quantiles).
    pred_inner_scaled = model.predict(x_inner_val, verbose=0)
    pred_inner_mw = np.asarray(pred_inner_scaled, dtype=float) * std + mean

    loss_curve = [float(v) for v in history.history["loss"]]
    val_loss_curve = [float(v) for v in history.history["val_loss"]]
    return {
        "model": model_name,
        "kind": kind,
        "use_calendar": use_calendar,
        "seed": seed,
        "n_params": int(model.count_params()),
        "loss": loss_curve,
        "val_loss": val_loss_curve,
        "epochs_run": len(loss_curve),
        "best_epoch": int(np.argmin(val_loss_curve) + 1),
        "elapsed_s": float(elapsed_s),
        "pred_val_mw": pred_mw,
        "pred_inner_val_mw": pred_inner_mw,
        "weights": [np.asarray(w) for w in model.get_weights()],
    }
