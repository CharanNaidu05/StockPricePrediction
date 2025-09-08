import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ------------------ Technical Indicators ------------------
def rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / (loss.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def macd(series, fast=12, slow=26, signal=9):
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def bollinger_bands(series, window=20, num_std=2):
    ma = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = ma + num_std * std
    lower = ma - num_std * std
    return upper, ma, lower

# ------------------ Feature Builder ------------------
def build_features(df, horizon=1, lags=(1,2), ma_windows=(5,10,20)):
    required_cols = {"Date","Open","High","Low","Close","Volume"}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"CSV missing required columns: {required_cols - set(df.columns)}")
    
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    
    df["Return_1d"] = df["Close"].pct_change()
    df["Volatility_10"] = df["Return_1d"].rolling(10).std()
    df["Range"] = (df["High"] - df["Low"]) / df["Open"].replace(0, np.nan)
    
    for w in ma_windows:
        df[f"MA_{w}"] = df["Close"].rolling(w).mean()
        df[f"EMA_{w}"] = ema(df["Close"], w)
    
    bb_u, bb_m, bb_l = bollinger_bands(df["Close"])
    df["BB_Upper"] = bb_u
    df["BB_Middle"] = bb_m
    df["BB_Lower"] = bb_l
    df["BB_Width"] = (bb_u - bb_l) / bb_m.replace(0, np.nan)
    
    df["RSI_14"] = rsi(df["Close"])
    macd_line, signal_line, hist = macd(df["Close"])
    df["MACD_Line"] = macd_line
    df["MACD_Signal"] = signal_line
    df["MACD_Hist"] = hist
    
    for L in lags:
        df[f"Close_lag_{L}"] = df["Close"].shift(L)
    
    df[f"Target_Close_t+{horizon}"] = df["Close"].shift(-horizon)
    df = df.dropna().reset_index(drop=True)
    
    feature_cols = [c for c in df.columns if c not in ["Date", f"Target_Close_t+{horizon}"]]
    X = df[feature_cols]
    y = df[f"Target_Close_t+{horizon}"]
    
    return df, X, y, feature_cols

# ------------------ Evaluation ------------------
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5  # works in all sklearn versions
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, mape

# ------------------ Recursive Forecast ------------------
def recursive_forecast(last_row, feature_cols, scaler, model, steps=5):
    preds = []
    current = last_row.copy()
    
    for _ in range(steps):
        X_curr = current[feature_cols].copy()
        X_curr_scaled = scaler.transform(X_curr)
        yhat = model.predict(X_curr_scaled)[0]
        preds.append(yhat)
        
        # update lag features
        for c in current.columns:
            if c.startswith("Close_lag_"):
                lag_n = int(c.split("_")[-1])
                if lag_n == 1:
                    current[c] = current["Close"]
                else:
                    prev_col = f"Close_lag_{lag_n-1}"
                    current[c] = current.get(prev_col, current[c])
        current["Close"] = yhat
        
        # update moving averages
        for w in [5,10,20]:
            ma_col = f"MA_{w}"
            ema_col = f"EMA_{w}"
            if ma_col in current.columns:
                current[ma_col] = (current[ma_col]*(w-1) + yhat)/w
            if ema_col in current.columns:
                alpha = 2/(w+1)
                current[ema_col] = alpha*yhat + (1-alpha)*current[ema_col]
    
    return pd.DataFrame({"Step": np.arange(1, steps+1), "Pred_Close": preds})

# ------------------ Main ------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="your_stock_data.csv")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train_size", type=float, default=0.8)
    parser.add_argument("--future", type=int, default=5)
    args = parser.parse_args()
    
    df_raw = pd.read_csv(args.csv)
    print(f"[INFO] Loaded {len(df_raw)} rows")
    
    df_feat, X, y, feature_cols = build_features(df_raw, horizon=args.horizon)
    print(f"[INFO] Feature matrix shape: {X.shape}")
    
    split = int(len(X)*args.train_size)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    models = [
        ("LinearRegression", LinearRegression()),
        ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
    ]
    
    results = []
    preds_test = {}
    
    for name, mdl in models:
        print(f"[INFO] Training {name}...")
        mdl.fit(X_train_s, y_train)
        y_hat = mdl.predict(X_test_s)
        mae, rmse, mape = evaluate(y_test, y_hat)
        print(f"{name} -> MAE: {mae:.3f}, RMSE: {rmse:.3f}, MAPE: {mape:.2f}%")
        results.append((name, mae, rmse, mape))
        preds_test[name] = y_hat
    
    best_model_name = sorted(results, key=lambda x:x[2])[0][0]  # RMSE
    best_model = [m for m in models if m[0]==best_model_name][0][1]
    
    # Train best model on all data
    scaler_all = StandardScaler()
    X_all_s = scaler_all.fit_transform(X)
    best_model.fit(X_all_s, y)
    
    # Recursive future forecast
    last_row = X.tail(1).copy()
    future_df = recursive_forecast(last_row, feature_cols, scaler_all, best_model, steps=args.future)
    print("\n=== Future Forecast ===")
    print(future_df)
    
    # Save files
    future_df.to_csv("future_forecast.csv", index=False)
    print("[INFO] Saved: future_forecast.csv")
    
    plt.figure(figsize=(10,5))
    plt.plot(y_test.values, label="Actual")
    plt.plot(preds_test[best_model_name], label=f"Predicted ({best_model_name})")
    plt.title("Actual vs Predicted (Test Set)")
    plt.xlabel("Test Index")
    plt.ylabel("Close Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig("test_pred_vs_actual.png", dpi=150)
    print("[INFO] Saved: test_pred_vs_actual.png")

if __name__ == "__main__":
    main()