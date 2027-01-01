import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import json
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Sales Forecasting Using Data Science & ML", layout="wide")
st.title("Sales Forecasting Using Data Science & ML")

# -----------------------------
# FILE UPLOAD
# -----------------------------
uploaded_file = st.file_uploader("Upload CSV, Excel, or JSON File", type=["csv", "xlsx", "json"])

max_rows_option = st.selectbox(
    "Rows to use for processing",
    ["Use all rows", "Use first 50,000 rows", "Use first 100,000 rows"],
    index=0
)

if uploaded_file is not None:

    # -----------------------------
    # FILE READER
    # -----------------------------
    def read_uploaded_file(file):
        file_name = file.name.lower()

        def try_excel_first():
            try:
                file.seek(0)
                return pd.read_excel(file)
            except Exception:
                return None

        if file_name.endswith(".csv"):
            excel_df = try_excel_first()
            if excel_df is not None and not excel_df.empty:
                return excel_df

            csv_attempts = [
                {"encoding": "utf-8", "sep": ",", "engine": "python"},
                {"encoding": "latin1", "sep": ",", "engine": "python"},
                {"encoding": "ISO-8859-1", "sep": ",", "engine": "python"},
                {"encoding": "utf-8", "sep": ";", "engine": "python"},
                {"encoding": "latin1", "sep": ";", "engine": "python"},
            ]

            for attempt in csv_attempts:
                try:
                    file.seek(0)
                    df = pd.read_csv(
                        file,
                        encoding=attempt["encoding"],
                        sep=attempt["sep"],
                        engine=attempt["engine"],
                        on_bad_lines="skip"
                    )
                    if df is not None and not df.empty:
                        return df
                except Exception:
                    continue

            raise ValueError(
                "Could not read CSV file. It may contain broken rows, wrong separators, or may actually be an Excel file."
            )

        elif file_name.endswith(".xlsx"):
            try:
                file.seek(0)
                return pd.read_excel(file)
            except Exception as e:
                raise ValueError(f"Could not read Excel file: {e}")

        elif file_name.endswith(".json"):
            try:
                file.seek(0)
                return pd.read_json(file)
            except Exception:
                pass

            try:
                file.seek(0)
                return pd.read_json(file, lines=True)
            except Exception:
                pass

            try:
                file.seek(0)
                raw = json.load(file)

                if isinstance(raw, list):
                    return pd.json_normalize(raw)

                if isinstance(raw, dict):
                    for key in ["data", "records", "items", "results"]:
                        if key in raw:
                            return pd.json_normalize(raw[key])

                    return pd.json_normalize(raw)

            except Exception as e:
                raise ValueError(f"Unable to parse JSON file: {e}")

        else:
            raise ValueError("Unsupported file format. Please upload CSV, XLSX, or JSON.")

    # -----------------------------
    # READ DATA
    # -----------------------------
    try:
        data = read_uploaded_file(uploaded_file)
    except Exception as e:
        st.error(f"Error reading file: {e}")
        st.stop()

    if data is None or len(data) == 0:
        st.error("Uploaded file is empty or could not be read.")
        st.stop()

    if max_rows_option == "Use first 50,000 rows":
        data = data.head(50000).copy()
    elif max_rows_option == "Use first 100,000 rows":
        data = data.head(100000).copy()

    st.subheader("Dataset Preview")
    st.dataframe(data.head(), use_container_width=True)

    st.write("Dataset Shape:", data.shape)
    st.write("Columns:", list(data.columns))

    # -----------------------------
    # HELPERS
    # -----------------------------
    def clean_numeric_column(series):
        cleaned = (
            series.astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("$", "", regex=False)
            .str.replace("₹", "", regex=False)
            .str.replace("€", "", regex=False)
            .str.replace("£", "", regex=False)
            .str.replace("%", "", regex=False)
            .str.replace("Rs.", "", regex=False)
            .str.replace("Rs", "", regex=False)
            .str.replace("rs.", "", regex=False)
            .str.replace("rs", "", regex=False)
            .str.replace("INR", "", regex=False)
            .str.replace("inr", "", regex=False)
            .str.replace("USD", "", regex=False)
            .str.replace("usd", "", regex=False)
            .str.replace("EUR", "", regex=False)
            .str.replace("eur", "", regex=False)
            .str.replace("GBP", "", regex=False)
            .str.replace("gbp", "", regex=False)
            .str.replace("--", "", regex=False)
            .str.replace("null", "", regex=False)
            .str.replace("NULL", "", regex=False)
            .str.replace("none", "", regex=False)
            .str.replace("None", "", regex=False)
            .str.replace("nan", "", regex=False)
            .str.replace("NaN", "", regex=False)
            .str.replace(" ", "", regex=False)
            .str.strip()
        )
        return pd.to_numeric(cleaned, errors="coerce")

    def preprocess_data(df, target_col, date_column=None):
        temp = df.copy()

        if date_column is not None and date_column in temp.columns:
            temp[date_column] = pd.to_datetime(
                temp[date_column].astype(str).str.strip(),
                errors="coerce"
            )

        temp[target_col] = clean_numeric_column(temp[target_col])

        for col in temp.columns:
            if col == target_col or col == date_column:
                continue

            if temp[col].dtype == "object":
                temp[col] = temp[col].fillna("Unknown")
            else:
                if temp[col].isna().all():
                    temp[col] = temp[col].fillna(0)
                else:
                    temp[col] = temp[col].fillna(temp[col].median())

        return temp

    def evaluate_predictions(y_true, y_pred):
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))

        if len(np.unique(y_true)) <= 1:
            r2 = 0.0
        else:
            r2 = r2_score(y_true, y_pred)

        return mae, rmse, r2

    def plot_feature_importance(fi_df):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(
            fi_df["Feature"][::-1],
            fi_df["Importance"][::-1]
        )
        ax.set_title("Feature Importance (Random Forest)")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Features")
        ax.grid(True)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # -----------------------------
    # SMART COLUMN SELECTION
    # -----------------------------
    st.subheader("Select Columns")

    all_columns = list(data.columns)

    preferred_date_names = [
        "date", "salesdate", "orderdate", "transactiondate",
        "invoice_date", "order_date", "billing_date", "created_at"
    ]

    preferred_target_names = [
        "sales", "sale", "revenue", "amount", "price",
        "total", "profit", "income", "value", "qty", "quantity",
        "item_outlet_sales"
    ]

    date_options = ["None"] + all_columns
    default_date_index = 0
    for i, col in enumerate(date_options):
        if str(col).strip().lower() in preferred_date_names:
            default_date_index = i
            break

    selected_date = st.selectbox(
        "Select Date Column (Optional)",
        date_options,
        index=default_date_index
    )

    date_col = None if selected_date == "None" else selected_date

    numeric_like_columns = []
    for col in all_columns:
        if col == date_col:
            continue
        numeric_version = clean_numeric_column(data[col])
        valid_ratio = numeric_version.notna().mean()
        if valid_ratio >= 0.5:
            numeric_like_columns.append(col)

    preferred_target = None
    for col in numeric_like_columns:
        if str(col).strip().lower() in preferred_target_names:
            preferred_target = col
            break

    if preferred_target is None and numeric_like_columns:
        preferred_target = numeric_like_columns[0]

    target_options = [col for col in all_columns if col != date_col]

    if not target_options:
        st.error("No valid columns available for target selection.")
        st.stop()

    default_target_index = 0
    if preferred_target in target_options:
        default_target_index = target_options.index(preferred_target)

    target = st.selectbox(
        "Select Target Column",
        target_options,
        index=default_target_index
    )

    if date_col is not None and target == date_col:
        st.error("Target column and Date column cannot be the same.")
        st.stop()

    # -----------------------------
    # TIME SERIES HELPERS
    # -----------------------------
    def prepare_time_series(input_data, target_col, date_column):
        if date_column is None or date_column not in input_data.columns:
            return None

        ts = input_data[[date_column, target_col]].copy()
        ts[date_column] = pd.to_datetime(ts[date_column], errors="coerce")
        ts[target_col] = clean_numeric_column(ts[target_col])

        ts = ts.dropna(subset=[date_column, target_col])

        if len(ts) == 0:
            return None

        ts = ts.sort_values(date_column)
        ts = ts.groupby(date_column, as_index=True)[target_col].sum()
        ts = ts.resample("D").sum()
        ts = ts.replace([np.inf, -np.inf], np.nan)
        ts = ts.ffill().bfill()

        if ts.isna().all():
            return None

        return ts

    def add_time_features(ts_df):
        df = ts_df.copy()
        df["Year"] = df.index.year
        df["Month"] = df.index.month
        df["Day"] = df.index.day
        df["DayOfWeek"] = df.index.dayofweek
        df["Quarter"] = df.index.quarter
        df["DayOfYear"] = df.index.dayofyear
        df["WeekOfYear"] = df.index.isocalendar().week.astype(int)
        df["IsMonthStart"] = df.index.is_month_start.astype(int)
        df["IsMonthEnd"] = df.index.is_month_end.astype(int)
        return df

    def get_feature_config(attempt_number):
        if attempt_number == 0:
            return {
                "lags": [1, 2, 3, 7, 14, 30],
                "rolling_windows": [3, 7, 14],
                "std_windows": [7, 14]
            }
        elif attempt_number == 1:
            return {
                "lags": [1, 2, 3, 7, 14],
                "rolling_windows": [3, 7],
                "std_windows": [7]
            }
        else:
            return {
                "lags": [1, 2, 7],
                "rolling_windows": [3, 7],
                "std_windows": [7]
            }

    def add_lag_features(ts_df, target_col, feature_config=None):
        df = ts_df.copy()

        default_config = {
            "lags": [1, 2, 3, 7, 14, 30],
            "rolling_windows": [3, 7, 14],
            "std_windows": [7, 14]
        }

        if feature_config is None:
            feature_config = default_config

        for lag in feature_config.get("lags", []):
            df[f"lag_{lag}"] = df[target_col].shift(lag)

        for window in feature_config.get("rolling_windows", []):
            df[f"rolling_mean_{window}"] = df[target_col].shift(1).rolling(window=window).mean()

        for window in feature_config.get("std_windows", []):
            df[f"rolling_std_{window}"] = df[target_col].shift(1).rolling(window=window).std()

        return df

    def build_supervised_time_series(input_data, target_col, date_column, feature_config=None):
        ts = prepare_time_series(input_data, target_col, date_column)

        if ts is None or len(ts) < 25:
            return None, None

        df = pd.DataFrame({target_col: ts})
        df = add_time_features(df)
        df = add_lag_features(df, target_col, feature_config=feature_config)

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()

        if len(df) < 10:
            return ts, None

        return ts, df

    # -----------------------------
    # GENERAL ML HELPERS
    # -----------------------------
    def create_general_features(df, target_col, date_column=None, auto_feature_level=0):
        temp = df.copy()

        if date_column is not None and date_column in temp.columns:
            temp[date_column] = pd.to_datetime(temp[date_column], errors="coerce")
            temp["Year"] = temp[date_column].dt.year
            temp["Month"] = temp[date_column].dt.month
            temp["Day"] = temp[date_column].dt.day
            temp["DayOfWeek"] = temp[date_column].dt.dayofweek

        if auto_feature_level >= 1:
            numeric_cols = temp.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols = [c for c in numeric_cols if c != target_col]

            for col in numeric_cols[:5]:
                temp[f"{col}_squared"] = temp[col] ** 2

        if auto_feature_level >= 2:
            numeric_cols = temp.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols = [c for c in numeric_cols if c != target_col]

            added = 0
            for i in range(len(numeric_cols)):
                for j in range(i + 1, len(numeric_cols)):
                    if added >= 5:
                        break
                    c1 = numeric_cols[i]
                    c2 = numeric_cols[j]
                    temp[f"{c1}_x_{c2}"] = temp[c1] * temp[c2]
                    added += 1
                if added >= 5:
                    break

        X = temp.drop(columns=[target_col, date_column], errors="ignore")
        X = pd.get_dummies(X, drop_first=True)
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)
        X = X.loc[:, X.nunique(dropna=False) > 1]

        y = clean_numeric_column(temp[target_col])

        valid_index = y.dropna().index
        X = X.loc[valid_index]
        y = y.loc[valid_index]

        if auto_feature_level >= 1 and not X.empty:
            corr_df = pd.concat([X, y.rename(target_col)], axis=1)
            corr = corr_df.corr(numeric_only=True)

            if target_col in corr.columns:
                corr_target = corr[target_col].abs().sort_values(ascending=False)
                keep = corr_target[corr_target >= 0.01].index.tolist()

                if target_col in keep:
                    keep.remove(target_col)

                if len(keep) > 0:
                    X = X[[c for c in X.columns if c in keep]]

        return X, y

    # -----------------------------
    # TRAIN MODELS
    # -----------------------------
    def train_models(input_data, target_col, date_column=None, attempt_number=0):
        from sklearn.linear_model import LinearRegression
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split
        from statsmodels.tsa.arima.model import ARIMA

        model_results = {}
        pred_lr = None
        pred_rf = None
        arima_actual = None
        arima_forecast = None
        rf_model = None
        lr_model = None
        X_test = None
        y_test = None
        feature_importance_df = None
        historical_ts = None
        training_columns = None
        best_arima_order = None

        if date_column is not None and date_column in input_data.columns:
            feature_config = get_feature_config(attempt_number)
            historical_ts, supervised_df = build_supervised_time_series(
                input_data, target_col, date_column, feature_config=feature_config
            )

            if supervised_df is None or len(supervised_df) < 10:
                model_results["Linear Regression"] = ("Not Enough Time Series Data",) * 3
                model_results["Random Forest"] = ("Not Enough Time Series Data",) * 3
            else:
                X = supervised_df.drop(columns=[target_col])
                y = supervised_df[target_col]

                split_index = int(len(supervised_df) * 0.8)

                if split_index < 5 or len(supervised_df) - split_index < 1:
                    model_results["Linear Regression"] = ("Not Enough Split Data",) * 3
                    model_results["Random Forest"] = ("Not Enough Split Data",) * 3
                else:
                    X_train = X.iloc[:split_index]
                    X_test = X.iloc[split_index:]
                    y_train = y.iloc[:split_index]
                    y_test = y.iloc[split_index:]

                    training_columns = X_train.columns.tolist()

                    try:
                        lr_model = LinearRegression()
                        lr_model.fit(X_train, y_train)
                        pred_lr = np.maximum(0, lr_model.predict(X_test))
                        model_results["Linear Regression"] = evaluate_predictions(y_test, pred_lr)
                    except Exception:
                        model_results["Linear Regression"] = ("Linear Regression Failed",) * 3

                    try:
                        rf_model = RandomForestRegressor(
                            n_estimators=200,
                            max_depth=10 if attempt_number == 0 else 8,
                            min_samples_split=5,
                            min_samples_leaf=2,
                            random_state=42,
                            n_jobs=-1
                        )
                        rf_model.fit(X_train, y_train)
                        pred_rf = np.maximum(0, rf_model.predict(X_test))
                        model_results["Random Forest"] = evaluate_predictions(y_test, pred_rf)

                        feature_importance_df = pd.DataFrame({
                            "Feature": X_train.columns,
                            "Importance": rf_model.feature_importances_
                        }).sort_values(by="Importance", ascending=False).head(15)
                    except Exception:
                        model_results["Random Forest"] = ("Random Forest Failed",) * 3

            try:
                if historical_ts is None or len(historical_ts) < 20:
                    model_results["ARIMA"] = ("Not Enough Time Series Data",) * 3
                else:
                    ts_for_arima = historical_ts.tail(min(500, len(historical_ts)))
                    split_index = int(len(ts_for_arima) * 0.8)
                    train_ts = ts_for_arima.iloc[:split_index]
                    test_ts = ts_for_arima.iloc[split_index:]

                    if len(train_ts) < 8 or len(test_ts) < 1:
                        model_results["ARIMA"] = ("Not Enough Split Data",) * 3
                    else:
                        if attempt_number == 0:
                            orders_to_try = [(1, 1, 1), (2, 1, 2), (3, 1, 1), (5, 1, 0), (0, 1, 1)]
                        elif attempt_number == 1:
                            orders_to_try = [(1, 1, 0), (0, 1, 1), (2, 1, 1), (2, 1, 0)]
                        else:
                            orders_to_try = [(1, 1, 1), (1, 1, 0), (0, 1, 1)]

                        best_rmse = np.inf
                        best_metrics = None
                        best_forecast = None

                        for order in orders_to_try:
                            try:
                                model = ARIMA(train_ts, order=order)
                                fitted = model.fit()
                                forecast_res = fitted.get_forecast(steps=len(test_ts))
                                forecast = np.array(forecast_res.predicted_mean)

                                metrics = evaluate_predictions(test_ts.values, forecast)
                                rmse = metrics[1]

                                if rmse < best_rmse:
                                    best_rmse = rmse
                                    best_metrics = metrics
                                    best_forecast = np.array(forecast)
                                    best_arima_order = order
                            except Exception:
                                continue

                        if best_metrics is not None:
                            arima_actual = test_ts.values
                            arima_forecast = np.maximum(0, best_forecast)
                            model_results["ARIMA"] = best_metrics
                        else:
                            model_results["ARIMA"] = ("ARIMA Failed",) * 3
            except Exception:
                model_results["ARIMA"] = ("Error",) * 3

        else:
            X, y = create_general_features(
                input_data, target_col, date_column, auto_feature_level=attempt_number
            )

            if len(X) < 2 or X.shape[1] == 0:
                model_results["Linear Regression"] = ("Not Enough Data",) * 3
                model_results["Random Forest"] = ("Not Enough Data",) * 3
            else:
                from sklearn.model_selection import train_test_split

                if len(X) > 10000:
                    X = X.sample(n=10000, random_state=42)
                    y = y.loc[X.index]

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )

                training_columns = X_train.columns.tolist()

                try:
                    lr_model = LinearRegression()
                    lr_model.fit(X_train, y_train)
                    pred_lr = np.maximum(0, lr_model.predict(X_test))
                    model_results["Linear Regression"] = evaluate_predictions(y_test, pred_lr)
                except Exception:
                    model_results["Linear Regression"] = ("Linear Regression Failed",) * 3

                try:
                    rf_model = RandomForestRegressor(
                        n_estimators=200,
                        max_depth=10 if attempt_number == 0 else 8,
                        min_samples_split=5,
                        min_samples_leaf=2,
                        random_state=42,
                        n_jobs=-1
                    )
                    rf_model.fit(X_train, y_train)
                    pred_rf = np.maximum(0, rf_model.predict(X_test))
                    model_results["Random Forest"] = evaluate_predictions(y_test, pred_rf)

                    feature_importance_df = pd.DataFrame({
                        "Feature": X_train.columns,
                        "Importance": rf_model.feature_importances_
                    }).sort_values(by="Importance", ascending=False).head(15)
                except Exception:
                    model_results["Random Forest"] = ("Random Forest Failed",) * 3

            model_results["ARIMA"] = ("Date Column Required",) * 3

        return {
            "results": model_results,
            "X_test": X_test,
            "y_test": y_test,
            "pred_lr": pred_lr,
            "pred_rf": pred_rf,
            "rf_model": rf_model,
            "lr_model": lr_model,
            "arima_actual": arima_actual,
            "arima_forecast": arima_forecast,
            "feature_importance_df": feature_importance_df,
            "historical_ts": historical_ts,
            "training_columns": training_columns,
            "best_arima_order": best_arima_order
        }

    # -----------------------------
    # MISSING HELPER FIX
    # -----------------------------
    def recursive_ml_forecast(ts, model, future_dates, attempt_number=0):
        history = ts.copy()
        future_preds = []

        feature_config = get_feature_config(attempt_number)
        lags = feature_config.get("lags", [])
        rolling_windows = feature_config.get("rolling_windows", [])
        std_windows = feature_config.get("std_windows", [])

        for next_date in future_dates:
            next_row = pd.DataFrame(index=[next_date])

            next_row["Year"] = next_date.year
            next_row["Month"] = next_date.month
            next_row["Day"] = next_date.day
            next_row["DayOfWeek"] = next_date.dayofweek
            next_row["Quarter"] = next_date.quarter
            next_row["DayOfYear"] = next_date.dayofyear
            next_row["WeekOfYear"] = int(next_date.isocalendar().week)
            next_row["IsMonthStart"] = int(next_date.is_month_start)
            next_row["IsMonthEnd"] = int(next_date.is_month_end)

            sales_values = history.values

            for lag in lags:
                next_row[f"lag_{lag}"] = sales_values[-lag] if len(sales_values) >= lag else 0

            for window in rolling_windows:
                next_row[f"rolling_mean_{window}"] = np.mean(sales_values[-window:]) if len(sales_values) >= window else 0

            for window in std_windows:
                next_row[f"rolling_std_{window}"] = np.std(sales_values[-window:]) if len(sales_values) >= window else 0

            pred = model.predict(next_row)[0]
            pred = max(0, float(pred))

            future_preds.append(pred)
            history.loc[next_date] = pred

        return np.array(future_preds)

    # -----------------------------
    # PLOTTING
    # -----------------------------
    def plot_actual_vs_predicted(actual, predicted, target_col, model_name, label="Predicted", max_points=60):
        actual = actual[:max_points]
        predicted = predicted[:max_points]
        x = range(1, len(actual) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"{model_name} — Actual vs {label}", fontsize=14, fontweight="bold", y=1.01)

        ax = axes[0]
        ax.plot(x, actual, linewidth=2, marker="o", ms=4, label="Actual")
        ax.plot(x, predicted, linewidth=2, marker="s", ms=4, linestyle="--", label=label)
        ax.fill_between(x, actual, predicted, alpha=0.08)
        ax.set_xlabel("Record #")
        ax.set_ylabel(target_col)
        ax.legend()
        ax.grid(True)

        ax2 = axes[1]
        ax2.scatter(actual, predicted, alpha=0.6, s=30)
        lim = [min(actual.min(), predicted.min()) * 0.95, max(actual.max(), predicted.max()) * 1.05]
        ax2.plot(lim, lim, "--", linewidth=1)
        ax2.set_xlabel("Actual")
        ax2.set_ylabel(label)
        ax2.set_title("Scatter — Actual vs Predicted")
        ax2.grid(True)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    def plot_model_comparison(result_df: pd.DataFrame):
        numeric_df = result_df[["MAE", "RMSE"]].apply(pd.to_numeric, errors="coerce").dropna()
        if numeric_df.empty:
            st.warning("No numeric model metrics to plot.")
            return

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle("Model Comparison", fontsize=13, fontweight="bold")

        for ax, metric in zip(axes, ["MAE", "RMSE"]):
            vals = numeric_df[metric]
            bars = ax.bar(vals.index, vals.values, width=0.5)
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=4)
            ax.set_title(metric, fontweight="bold")
            ax.set_ylabel("Error")
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", rotation=15)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    def plot_forecast_with_ci(historical_ts: pd.Series, forecast_df: pd.DataFrame, target_col: str, used_model: str):
        fig, ax = plt.subplots(figsize=(14, 5))
        hist = historical_ts.tail(90)
        ax.plot(hist.index, hist.values, linewidth=2, label="Historical")

        fdf = forecast_df
        ax.plot(fdf["Date"], fdf["Forecasted"], linewidth=2.5, marker="o", ms=4, label="Forecast")

        if "Lower_CI" in fdf.columns and "Upper_CI" in fdf.columns:
            ax.fill_between(fdf["Date"], fdf["Lower_CI"], fdf["Upper_CI"], alpha=0.15, label="95% CI")

        ax.plot([hist.index[-1], fdf["Date"].iloc[0]],
                [hist.values[-1], fdf["Forecasted"].iloc[0]],
                linewidth=1.5, linestyle=":")

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        fig.autofmt_xdate(rotation=30)
        ax.set_title(f"Next 30 Days Forecast — {used_model}", fontsize=13, fontweight="bold")
        ax.set_ylabel(target_col)
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # -----------------------------
    # FORECAST 30 DAYS
    # -----------------------------
    def forecast_next_30_days(input_data, target_col, date_column, best_model_name,
                              trained_lr=None, trained_rf=None, attempt_number=0):
        from statsmodels.tsa.arima.model import ARIMA

        if date_column is None or date_column not in input_data.columns:
            return None, "Future 30 days forecast requires a date column."

        ts = prepare_time_series(input_data, target_col, date_column)

        if ts is None or len(ts) < 20:
            return None, "Not enough time-series data to forecast the next 30 days."

        today_date = pd.Timestamp.today().normalize()
        future_dates = pd.date_range(start=today_date, periods=30, freq="D")

        if best_model_name == "ARIMA":
            orders_to_try = [(1, 1, 1), (2, 1, 2), (0, 1, 1), (1, 1, 0)]
            best_forecast = None
            best_order = None
            best_aic = np.inf
            best_lower = None
            best_upper = None

            for order in orders_to_try:
                try:
                    model = ARIMA(ts.tail(min(500, len(ts))), order=order)
                    fitted = model.fit()

                    if fitted.aic < best_aic:
                        forecast_res = fitted.get_forecast(steps=30)
                        ci = forecast_res.conf_int(alpha=0.05)

                        best_aic = fitted.aic
                        best_order = order
                        best_forecast = np.array(forecast_res.predicted_mean)
                        best_lower = ci.iloc[:, 0].values
                        best_upper = ci.iloc[:, 1].values
                except Exception:
                    continue

            if best_forecast is None:
                return None, "ARIMA could not generate future forecast."

            future_forecast_df = pd.DataFrame({
                "Date": future_dates,
                "Forecasted_Sales": np.maximum(0, best_forecast),
                "Lower_CI": best_lower,
                "Upper_CI": best_upper
            })

            return {
                "historical_ts": ts,
                "future_forecast_df": future_forecast_df,
                "used_model": "ARIMA",
                "used_order": best_order
            }, None

        elif best_model_name == "Linear Regression":
            if trained_lr is None:
                return None, "Linear Regression model not available."

            future_pred = recursive_ml_forecast(ts, trained_lr, future_dates, attempt_number=attempt_number)
            recent_std = float(ts.tail(30).std()) if len(ts) >= 30 else float(ts.std())

            future_forecast_df = pd.DataFrame({
                "Date": future_dates,
                "Forecasted_Sales": future_pred,
                "Lower_CI": np.maximum(0, future_pred - 1.96 * recent_std),
                "Upper_CI": future_pred + 1.96 * recent_std
            })

            return {
                "historical_ts": ts,
                "future_forecast_df": future_forecast_df,
                "used_model": "Linear Regression",
                "used_order": None
            }, None

        elif best_model_name == "Random Forest":
            if trained_rf is None:
                return None, "Random Forest model not available."

            future_pred = recursive_ml_forecast(ts, trained_rf, future_dates, attempt_number=attempt_number)
            recent_std = float(ts.tail(30).std()) if len(ts) >= 30 else float(ts.std())

            future_forecast_df = pd.DataFrame({
                "Date": future_dates,
                "Forecasted_Sales": future_pred,
                "Lower_CI": np.maximum(0, future_pred - 1.96 * recent_std),
                "Upper_CI": future_pred + 1.96 * recent_std
            })

            return {
                "historical_ts": ts,
                "future_forecast_df": future_forecast_df,
                "used_model": "Random Forest",
                "used_order": None
            }, None

        return None, "Unsupported model."

    # -----------------------------
    # PREPROCESSING
    # -----------------------------
    st.subheader("Data Preprocessing")

    data = preprocess_data(data, target, date_col)

    st.write("After Preprocessing:")
    st.dataframe(data.head(), use_container_width=True)

    # -----------------------------
    # MODEL TRAINING & EVALUATION
    # -----------------------------
    st.subheader("Model Training & Evaluation")

    numeric_target_preview = pd.to_numeric(data[target], errors="coerce")
    valid_target_count = int(numeric_target_preview.notna().sum())

    if valid_target_count == 0:
        st.error(
            f"The selected target column '{target}' does not contain numeric values. "
            f"Please choose a numeric sales-like column."
        )
        st.stop()

    if data[target].dropna().empty:
        st.error("Target column does not contain valid numeric data.")
        st.stop()

    target_series = data[target].dropna()
    target_mean = float(target_series.mean()) if len(target_series) > 0 else 0.0

    if target_mean <= 0:
        threshold_rmse = 1.0
    else:
        threshold_rmse = target_mean * 0.5

    max_loops = 2
    loop_count = 0
    threshold_satisfied = False

    final_results = None
    final_X_test = None
    final_y_test = None
    final_pred_lr = None
    final_pred_rf = None
    final_rf_model = None
    final_lr_model = None
    final_arima_actual = None
    final_arima_forecast = None
    final_best_model = None
    final_feature_importance_df = None
    final_historical_ts = None
    final_attempt_number = 0
    final_best_arima_order = None

    while loop_count <= max_loops:
        if loop_count == 0:
            st.info("Initial training started")
        else:
            st.warning(f"Retraining attempt {loop_count} after auto feature engineering")

        with st.spinner("Training models... please wait"):
            train_output = train_models(
                data,
                target,
                date_col,
                attempt_number=loop_count
            )

        results = train_output["results"]
        X_test = train_output["X_test"]
        y_test = train_output["y_test"]
        pred_lr = train_output["pred_lr"]
        pred_rf = train_output["pred_rf"]
        rf_model = train_output["rf_model"]
        lr_model = train_output["lr_model"]
        arima_actual = train_output["arima_actual"]
        arima_forecast = train_output["arima_forecast"]
        feature_importance_df = train_output["feature_importance_df"]
        historical_ts = train_output["historical_ts"]
        best_arima_order = train_output["best_arima_order"]

        result_df = pd.DataFrame(results, index=["MAE", "RMSE", "R2"]).T
        st.dataframe(result_df, use_container_width=True)

        valid_models = {
            k: v for k, v in results.items()
            if isinstance(v[0], (int, float, np.floating))
        }

        if not valid_models:
            st.error("No valid models available for this dataset.")
            break

        best_model = min(valid_models, key=lambda x: valid_models[x][1])
        best_rmse = valid_models[best_model][1]

        st.success(f"Best Model: {best_model}")
        st.write(f"Best Model RMSE: {best_rmse:.4f}")
        st.write(f"Threshold RMSE: {threshold_rmse:.4f}")

        final_results = result_df
        final_X_test = X_test
        final_y_test = y_test
        final_pred_lr = pred_lr
        final_pred_rf = pred_rf
        final_rf_model = rf_model
        final_lr_model = lr_model
        final_arima_actual = arima_actual
        final_arima_forecast = arima_forecast
        final_best_model = best_model
        final_feature_importance_df = feature_importance_df
        final_historical_ts = historical_ts
        final_attempt_number = loop_count
        final_best_arima_order = best_arima_order

        if best_rmse < threshold_rmse:
            threshold_satisfied = True
            st.success("Best model satisfies threshold condition")
            break

        loop_count += 1

        if loop_count > max_loops:
            threshold_satisfied = False
            break

        if date_col is not None and date_col in data.columns:
            next_feature_config = get_feature_config(loop_count)
            st.write("Auto feature engineering applied for time-series forecast:")
            st.write({
                "lags": next_feature_config["lags"],
                "rolling_windows": next_feature_config["rolling_windows"],
                "std_windows": next_feature_config["std_windows"]
            })
        else:
            st.write(f"Auto feature engineering level applied for non-date dataset: Level {loop_count}")

    # -----------------------------
    # SHOW OUTPUT
    # -----------------------------
    if threshold_satisfied:

        st.subheader("Feature Importance (Random Forest)")
        if final_feature_importance_df is not None and not final_feature_importance_df.empty:
            plot_feature_importance(final_feature_importance_df)
            st.dataframe(final_feature_importance_df, use_container_width=True)
        else:
            st.warning("Feature importance not available.")

        st.subheader("Final Forecast Output")

        actual_values = None
        predicted_values = None
        label_name = "Predicted"

        if final_best_model == "Linear Regression" and final_y_test is not None and final_pred_lr is not None:
            actual_values = final_y_test.values
            predicted_values = final_pred_lr

        elif final_best_model == "Random Forest" and final_y_test is not None and final_pred_rf is not None:
            actual_values = final_y_test.values
            predicted_values = final_pred_rf

        elif final_best_model == "ARIMA" and final_arima_actual is not None and final_arima_forecast is not None:
            actual_values = final_arima_actual
            predicted_values = final_arima_forecast
            label_name = "Forecasted"

        if actual_values is not None and predicted_values is not None:
            plot_actual_vs_predicted(actual_values, predicted_values, target, final_best_model, label_name)

            compare_df = pd.DataFrame({
                "Actual": actual_values[:60],
                label_name: predicted_values[:60]
            })
            st.dataframe(compare_df, use_container_width=True)

        st.subheader("Model Comparison")
        if final_results is not None:
            plot_model_comparison(final_results)

        st.subheader("Next 30 Days Sales Forecast")

        if date_col is None:
            st.warning("Select a real date column to enable next 30 days forecasting.")
        else:
            future_result, future_error = forecast_next_30_days(
                data,
                target,
                date_col,
                final_best_model,
                trained_lr=final_lr_model,
                trained_rf=final_rf_model,
                attempt_number=final_attempt_number
            )

            if future_error is not None:
                st.warning(future_error)
            else:
                future_forecast_df = future_result["future_forecast_df"]
                used_model = future_result["used_model"]
                used_order = future_result["used_order"]
                historical_ts = future_result["historical_ts"]

                c1, c2, c3 = st.columns(3)
                c1.metric("Model Used", used_model)
                if used_order:
                    c2.metric("ARIMA Order", str(used_order))
                c3.metric("Forecast Total", f"{future_forecast_df['Forecasted_Sales'].sum():,.2f}")

                plot_forecast_with_ci(
                    historical_ts,
                    future_forecast_df.rename(columns={"Forecasted_Sales": "Forecasted"}),
                    target,
                    used_model
                )

                st.dataframe(future_forecast_df, use_container_width=True)
                st.download_button(
                    "Download 30-day Forecast CSV",
                    future_forecast_df.to_csv(index=False).encode(),
                    file_name="forecast_30_days.csv",
                    mime="text/csv",
                )

        st.success("Forecasting Completed Successfully")

    else:
        st.error("Weak dataset detected. Threshold condition was not satisfied after 2 attempts, so no forecast output was generated.")

else:
    st.info("Please upload a CSV, Excel, or JSON file to start.")