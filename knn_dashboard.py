"""
ML Dashboard (Streamlit): KNN, Logistic, Naive Bayes & Linear Regression
-----------------------------------------------------------
Run with:
    pip install streamlit scikit-learn pandas numpy matplotlib
    streamlit run knn_dashboard.py

Inputs collected from the user: Weight (g) and Size (cm).

Models
    Classification : KNN Classifier, Logistic Regression, Naive Bayes -> predicts 'label'
    Regression     : KNN Regressor,  Linear Regression    -> predicts a number (e.g. 'price')

CSV format (optional upload): weight, size, label (for classification)
and/or any numeric column such as price (for regression).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    r2_score, mean_absolute_error, mean_squared_error,
)

st.set_page_config(page_title="ML Dashboard", page_icon="🤖", layout="wide")

CLF_MODELS = ["KNN Classifier", "Logistic Regression", "Naive Bayes"]
REG_MODELS = ["KNN Regressor", "Linear Regression"]


# ---------------------------------------------------------------- data
@st.cache_data
def make_demo_data(n_per_class: int = 100, seed: int = 42) -> pd.DataFrame:
    """Synthetic fruit data: weight (g), size (cm) -> label and price."""
    rng = np.random.default_rng(seed)
    classes = {
        "Cherry": (10, 2, 2.5, 0.4),
        "Apple": (150, 20, 7.5, 0.8),
        "Orange": (200, 25, 8.5, 0.7),
        "Banana": (120, 15, 18.0, 2.0),
        "Watermelon": (3000, 400, 25.0, 3.0),
    }
    rows = []
    for label, (w_mu, w_sd, s_mu, s_sd) in classes.items():
        w = rng.normal(w_mu, w_sd, n_per_class).clip(min=1)
        s = rng.normal(s_mu, s_sd, n_per_class).clip(min=0.5)
        price = (0.05 * w + 2.0 * s + rng.normal(0, 3, n_per_class)).clip(min=0.5)
        rows.append(pd.DataFrame(
            {"weight": w.round(1), "size": s.round(1), "label": label, "price": price.round(2)}
        ))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------- sidebar
st.sidebar.header("⚙️ Model settings")
uploaded = st.sidebar.file_uploader(
    "Optional: upload CSV (weight, size + label and/or a numeric target)", type="csv"
)
df = pd.read_csv(uploaded) if uploaded else make_demo_data()

if not {"weight", "size"}.issubset(df.columns):
    st.error("CSV must contain the columns: weight, size")
    st.stop()

df = df.copy()
df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
df["size"] = pd.to_numeric(df["size"], errors="coerce")
df = df.dropna(subset=["weight", "size"]).reset_index(drop=True)

has_label = "label" in df.columns
num_targets = [
    c for c in df.columns
    if c not in ("weight", "size", "label") and pd.api.types.is_numeric_dtype(df[c])
]
available = (CLF_MODELS if has_label else []) + (REG_MODELS if num_targets else [])
if not available:
    st.error("CSV needs a 'label' column (classification) or a numeric target column such as 'price' (regression).")
    st.stop()

model_name = st.sidebar.selectbox("Model", available)
is_clf = model_name in CLF_MODELS

if is_clf:
    target_col = "label"
elif len(num_targets) > 1:
    target_col = st.sidebar.selectbox("Target to predict", num_targets)
else:
    target_col = num_targets[0]
    st.sidebar.caption(f"Target: **{target_col}**")

df = df.dropna(subset=[target_col]).reset_index(drop=True)

# hyper-parameters (defaults are used by the 'compare' tab)
k, weights_opt, metric, C, var_smooth = 5, "uniform", "euclidean", 1.0, 1e-9
if "KNN" in model_name:
    k = st.sidebar.slider("Number of neighbors (k)", 1, 25, 5)
    weights_opt = st.sidebar.radio("Neighbor weighting", ["uniform", "distance"])
    metric = st.sidebar.selectbox("Distance metric", ["euclidean", "manhattan", "minkowski"])
if model_name == "Logistic Regression":
    C = st.sidebar.select_slider(
        "C (inverse regularization strength)", options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0
    )
if model_name == "Naive Bayes":
    var_smooth = st.sidebar.select_slider(
        "Variance smoothing", options=[1e-9, 1e-7, 1e-5, 1e-3, 1e-1], value=1e-9,
        format_func=lambda v: f"{v:g}",
    )
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)

# ----------------------------------------------------------------- model
# plain numpy arrays (avoids pandas/pyarrow indexing problems in scikit-learn)
X = np.array(df[["weight", "size"]].astype(float).values.tolist(), dtype=float)
if is_clf:
    y = np.array([str(v) for v in df[target_col].tolist()], dtype=object)
    if len(np.unique(y)) < 2:
        st.error("Need at least 2 different labels to train a classifier.")
        st.stop()
    _, counts = np.unique(y, return_counts=True)
    strat = y if counts.min() >= 2 else None
else:
    y = np.array(df[target_col].astype(float).values.tolist(), dtype=float)
    strat = None

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=strat
)
k = min(k, len(X_train))

scaler = StandardScaler().fit(X_train)  # weight >> size in magnitude, so scale
Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)


def build_model(name: str):
    if name == "KNN Classifier":
        return KNeighborsClassifier(n_neighbors=k, weights=weights_opt, metric=metric)
    if name == "KNN Regressor":
        return KNeighborsRegressor(n_neighbors=k, weights=weights_opt, metric=metric)
    if name == "Logistic Regression":
        return LogisticRegression(C=C, max_iter=1000)
    if name == "Naive Bayes":
        return GaussianNB(var_smoothing=var_smooth)
    return LinearRegression()


def score(name: str) -> float:
    m = build_model(name).fit(Xtr, y_train)
    p = m.predict(Xte)
    return accuracy_score(y_test, p) if is_clf else r2_score(y_test, p)


model = build_model(model_name).fit(Xtr, y_train)
y_pred = model.predict(Xte)

if is_clf:
    main_score = accuracy_score(y_test, y_pred)
else:
    main_score = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

# ------------------------------------------------------------------ main
st.title("🤖 ML Dashboard")
st.caption(f"**{model_name}** — enter a weight and a size to get a prediction.")

left, right = st.columns([1, 2])

with left:
    st.subheader("📥 Input")
    weight = st.number_input(
        "Weight (g)", min_value=0.0, max_value=float(max(10000.0, df["weight"].max() * 2)),
        value=float(df["weight"].median()), step=1.0,
    )
    size = st.number_input(
        "Size (cm)", min_value=0.0, max_value=float(max(100.0, df["size"].max() * 2)),
        value=float(df["size"].median()), step=0.1,
    )

point = np.array([[weight, size]])
point_scaled = scaler.transform(point)
pred = model.predict(point_scaled)[0]

is_knn = "KNN" in model_name
if is_knn:
    dist, idx = model.kneighbors(point_scaled, n_neighbors=k)
    nn_pts, nn_y = X_train[idx[0]], y_train[idx[0]]

with left:
    if is_clf:
        st.success(f"**Prediction: {pred}**")
        st.metric("Accuracy (test set)", f"{main_score:.1%}")
        st.write("Class probabilities")
        st.bar_chart(pd.Series(model.predict_proba(point_scaled)[0], index=model.classes_, name="probability"))
    else:
        st.success(f"**Predicted {target_col}: {pred:,.2f}**")
        c1, c2, c3 = st.columns(3)
        c1.metric("R²", f"{main_score:.3f}")
        c2.metric("MAE", f"{mae:.2f}")
        c3.metric("RMSE", f"{rmse:.2f}")
    st.metric("Training samples", len(X_train))

with right:
    fig, ax = plt.subplots(figsize=(8, 5))
    if is_clf:
        st.subheader("📊 Decision regions")
        classes = list(model.classes_)
        cmap = plt.get_cmap("tab10")
        colors = [cmap(i % 10) for i in range(len(classes))]

        wmin, wmax = X[:, 0].min(), X[:, 0].max()
        smin, smax = X[:, 1].min(), X[:, 1].max()
        pad = 0.05 * (smax - smin + 1e-9)
        log_x = wmin > 0
        xs = (np.geomspace(wmin * 0.8, wmax * 1.2, 150) if log_x
              else np.linspace(wmin - 0.05 * (wmax - wmin), wmax + 0.05 * (wmax - wmin), 150))
        ys = np.linspace(smin - pad, smax + pad, 150)
        gx, gy = np.meshgrid(xs, ys)
        zz = model.predict(scaler.transform(np.c_[gx.ravel(), gy.ravel()]))
        cls_index = {c: i for i, c in enumerate(classes)}
        Z = np.array([cls_index[v] for v in zz]).reshape(gx.shape)
        ax.contourf(gx, gy, Z, levels=np.arange(-0.5, len(classes) + 0.5), colors=colors, alpha=0.18)

        for i, label in enumerate(classes):
            m = y_train == label
            ax.scatter(X_train[m, 0], X_train[m, 1], s=18, color=colors[i], alpha=0.8, label=label)
        if is_knn:
            ax.scatter(nn_pts[:, 0], nn_pts[:, 1], s=90, facecolors="none",
                       edgecolors="black", linewidths=1.3, label=f"{k} nearest")
        ax.scatter(weight, size, marker="*", s=350, c="red", edgecolors="black",
                   label="Your input", zorder=5)
        ax.set_xlabel("Weight (g)")
        ax.set_ylabel("Size (cm)")
        if log_x:
            ax.set_xscale("log")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    else:
        st.subheader("📊 Actual vs predicted (test set)")
        ax.scatter(y_test, y_pred, alpha=0.7)
        lo, hi = float(min(y_test.min(), y_pred.min())), float(max(y_test.max(), y_pred.max()))
        ax.plot([lo, hi], [lo, hi], "k--", label="Perfect prediction")
        ax.set_xlabel(f"Actual {target_col}")
        ax.set_ylabel(f"Predicted {target_col}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    st.pyplot(fig)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Neighbors / Coefficients", "Test results", "Compare models", "Dataset"]
)

with tab1:
    if is_knn:
        st.write(f"The {k} nearest training points to your input:")
        st.dataframe(pd.DataFrame({
            "weight": nn_pts[:, 0].round(2),
            "size": nn_pts[:, 1].round(2),
            target_col: nn_y,
            "distance (scaled)": dist[0].round(3),
        }))
        if not is_clf:
            st.caption(f"KNN regression averages these neighbors' {target_col} values.")
    elif model_name == "Logistic Regression":
        st.write("Coefficients per class (on standardized features):")
        st.dataframe(pd.DataFrame(model.coef_, index=model.classes_, columns=["weight", "size"]).round(4))
        st.caption("Positive coefficient: a higher value of that feature pushes toward that class.")
    elif model_name == "Naive Bayes":
        mean, scale = scaler.mean_, scaler.scale_
        mu = model.theta_ * scale + mean          # back to original units
        sd = np.sqrt(model.var_) * scale
        st.write("What Naive Bayes learned for each class (original units):")
        st.dataframe(pd.DataFrame({
            "prior": model.class_prior_.round(3),
            "weight mean": mu[:, 0].round(2), "weight std": sd[:, 0].round(2),
            "size mean": mu[:, 1].round(2), "size std": sd[:, 1].round(2),
        }, index=model.classes_))
        st.caption("Gaussian Naive Bayes assumes weight and size are independent and "
                   "normally distributed within each class, then picks the class with the highest posterior probability.")
    else:
        coef_s, mean, scale = model.coef_, scaler.mean_, scaler.scale_
        coef = coef_s / scale
        intercept = float(model.intercept_ - np.sum(coef_s * mean / scale))
        st.write("Fitted equation (original units):")
        st.code(f"{target_col} = {intercept:.3f} + {coef[0]:.5f} × weight + {coef[1]:.4f} × size")

with tab2:
    if is_clf:
        cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
        st.write("Confusion matrix (rows = actual, columns = predicted)")
        st.dataframe(pd.DataFrame(cm, index=model.classes_, columns=model.classes_))
    else:
        res = pd.DataFrame({
            "weight": X_test[:, 0], "size": X_test[:, 1],
            f"actual {target_col}": y_test, f"predicted {target_col}": y_pred.round(2),
        })
        res["error"] = (res[f"predicted {target_col}"] - res[f"actual {target_col}"]).round(2)
        st.dataframe(res)

with tab3:
    names = CLF_MODELS if is_clf else REG_MODELS
    metric_label = "Accuracy" if is_clf else "R²"
    cmp = pd.DataFrame({
        "Model": names,
        f"{metric_label} (test)": [round(score(n), 4) for n in names],
        "Selected": ["◀" if n == model_name else "" for n in names],
    })
    st.dataframe(cmp, hide_index=True)
    if "KNN" in " ".join(names):
        st.caption(f"KNN models use the current k={k}, weighting={weights_opt}, metric={metric}.")

with tab4:
    st.dataframe(df)
    st.download_button("Download dataset", df.to_csv(index=False), "data.csv")
