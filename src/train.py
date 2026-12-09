"""Train and evaluate Hybrid GRU model reproducibly.
Run: PYTHONHASHSEED=0 python src/train.py --seed 42
"""
import argparse, hashlib, json, os, random
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Add, Concatenate, Dense, Dropout, Flatten, GRU, Input
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def add_hydro_features(df_part: pd.DataFrame) -> pd.DataFrame:
    df_c = df_part.copy()
    df_c["PREC_MA3"] = df_c["PRECTOTCORR"].rolling(window=3, min_periods=1).mean()
    df_c["PREC_LAG12"] = df_c["PRECTOTCORR"].shift(12).bfill()
    return df_c


def create_sequences(X_d, y_d, window):
    Xs, ys = [], []
    for i in range(window, len(X_d)):
        Xs.append(X_d[i - window : i])
        ys.append(y_d[i])
    return np.array(Xs), np.array(ys)


def build_hybrid_gru(seq_shape, cal_shape):
    inputs = Input(shape=seq_shape)
    input_cal = Input(shape=cal_shape)

    x = GRU(24, activation="tanh", kernel_regularizer=l2(0.005), recurrent_dropout=0.1)(inputs)
    x = Dropout(0.2)(x)
    x = Concatenate()([x, input_cal])
    x = Dense(12, activation="relu", kernel_regularizer=l2(0.005))(x)
    out_gru = Dense(1, activation="linear")(x)

    flat = Concatenate()([Flatten()(inputs), input_cal])
    out_lin = Dense(1, activation="linear", kernel_regularizer=l2(0.01))(flat)

    outputs = Add()([out_gru, out_lin])
    model = Model(inputs=[inputs, input_cal], outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="huber",
        metrics=["mae"],
    )
    return model


def main(seed=42, data_path="data/Dataset_Huanta_1.csv", epochs=800):
    set_seed(seed)
    df = pd.read_csv(data_path)

    features = [
        "T2M_MAX", "T2M_MIN", "RH2M", "ALLSKY_SFC_SW_DWN",
        "WS2M", "GWETROOT", "oni", "PRECTOTCORR",
        "PREC_MA3", "PREC_LAG12", "sin_mes", "cos_mes"
    ]

    # Temporal split FIRST (80/20) to prevent data leakage
    train_size = int(len(df) * 0.80)
    df_train = add_hydro_features(df.iloc[:train_size])
    df_test  = add_hydro_features(df.iloc[train_size:])

    X_train = df_train[features].values
    y_train = df_train[["PRECTOTCORR"]].values
    X_test  = df_test[features].values
    y_test_raw = df_test[["PRECTOTCORR"]].values

    # Fit scalers ONLY on training split
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train_sc = scaler_X.fit_transform(X_train)
    y_train_sc = scaler_y.fit_transform(np.log1p(y_train))
    X_test_sc  = scaler_X.transform(X_test)

    window_size = 12
    X_train_seq, y_train_seq = create_sequences(X_train_sc, y_train_sc, window_size)

    X_comb = np.vstack((X_train_sc[-window_size:], X_test_sc))
    y_comb = np.vstack((y_train_sc[-window_size:], np.zeros_like(y_test_raw)))
    X_test_seq, _ = create_sequences(X_comb, y_comb, window_size)

    X_train_cal = X_train_sc[window_size:, -3:]
    X_test_cal  = X_test_sc[:, -3:]

    model = build_hybrid_gru(X_train_seq.shape[1:], (3,))
    early_stop = EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5)

    model.fit(
        [X_train_seq, X_train_cal],
        y_train_seq,
        epochs=epochs,
        batch_size=16,
        validation_split=0.15,
        shuffle=False,
        callbacks=[early_stop, reduce_lr],
        verbose=0,
    )

    y_pred_scaled = model.predict([X_test_seq, X_test_cal], verbose=0)
    y_pred_mm = np.maximum(0, np.expm1(scaler_y.inverse_transform(y_pred_scaled)))

    mae = float(mean_absolute_error(y_test_raw, y_pred_mm))
    rmse = float(np.sqrt(mean_squared_error(y_test_raw, y_pred_mm)))
    r2 = float(r2_score(y_test_raw, y_pred_mm))
    nse = float(1 - (np.sum((y_test_raw - y_pred_mm) ** 2) / np.sum((y_test_raw - np.mean(y_test_raw)) ** 2)))

    return {
        "seed": seed,
        "data_md5": hashlib.md5(open(data_path, "rb").read()).hexdigest(),
        "mae_mm": round(mae, 4),
        "rmse_mm": round(rmse, 4),
        "r2": round(r2, 4),
        "nse": round(nse, 4),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    print(json.dumps(main(ap.parse_args().seed)))
