"""Page 4: Linear Regression, the fitted plane and residuals."""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3D projection)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import common as cm

st.set_page_config(page_title="Linear Regression", page_icon="📐", layout="wide")
st.title("📐 Linear Regression: the fitted plane and its errors")
st.caption("Linear regression fits a flat plane through the data: target = intercept + a × weight + b × size.")

df = cm.load_data("linreg")
targets = cm.numeric_targets(df)
if not targets:
    st.error("This page needs a numeric target column (such as 'price'). Use the demo data or add one to your CSV.")
    st.stop()

st.sidebar.header("⚙️ Settings")
target_col = st.sidebar.selectbox("Target to predict", targets) if len(targets) > 1 else targets[0]
if len(targets) == 1:
    st.sidebar.caption(f"Target: **{target_col}**")
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)
weight, size = cm.sidebar_inputs(df)

X, y = cm.regression_data(df, target_col)
X_train, X_test, y_train, y_test, _ = cm.split_scale(X, y, test_size)
model = LinearRegression().fit(X_train, y_train)  # raw units, so coefficients are directly readable
b0, (bw, bs) = float(model.intercept_), model.coef_
y_pred = model.predict(X_test)
pred = float(model.predict(np.array([[weight, size]]))[0])
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

st.success(f"**Predicted {target_col}: {pred:,.2f}**")
c1, c2, c3 = st.columns(3)
c1.metric("R² (test)", f"{r2:.3f}")
c2.metric("MAE (test)", f"{mae:.2f}")
c3.metric("RMSE (test)", f"{rmse:.2f}")
st.code(f"{target_col} = {b0:.3f} + {bw:.5f} × weight + {bs:.4f} × size")

left, right = st.columns([3, 2])

# ------------------------------------------------ 1) 3D plane
with left:
    st.subheader("1) The fitted plane")
    gw = np.linspace(X[:, 0].min(), X[:, 0].max(), 25)
    gs = np.linspace(X[:, 1].min(), X[:, 1].max(), 25)
    GW, GS = np.meshgrid(gw, gs)
    Z = model.predict(np.c_[GW.ravel(), GS.ravel()]).reshape(GW.shape)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(GW, GS, Z, alpha=0.3, color="tab:blue", linewidth=0)
    ax.scatter(X_train[:, 0], X_train[:, 1], y_train, s=10, color="tab:blue", alpha=0.7, label="train")
    ax.scatter(X_test[:, 0], X_test[:, 1], y_test, s=14, color="tab:orange", label="test")
    ax.scatter([weight], [size], [pred], s=250, marker="*", color="red", edgecolors="black", label="Your input")
    ax.set_xlabel("Weight (g)")
    ax.set_ylabel("Size (cm)")
    ax.set_zlabel(target_col)
    ax.legend(fontsize=8)
    st.pyplot(fig)
    st.caption("Points are real data; the translucent sheet is the model's prediction for every weight and size. "
               "The red star sits on the sheet at your input.")

# --------------------------------------------------- 2) residuals
res = y_test - y_pred
with right:
    st.subheader("2) Residuals (errors)")
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
    ax2.scatter(y_pred, res, alpha=0.7)
    ax2.axhline(0, color="red", ls="--")
    ax2.set_xlabel(f"Predicted {target_col}")
    ax2.set_ylabel("Actual − predicted")
    ax2.grid(alpha=0.3)
    st.pyplot(fig2)
    st.caption("Points should scatter randomly around the red line. A curve or funnel means a straight plane is not enough.")

    fig3, ax3 = plt.subplots(figsize=(5.5, 3))
    ax3.hist(res, bins=20, color="steelblue", edgecolor="white")
    ax3.axvline(0, color="red", ls="--")
    ax3.set_xlabel("Residual")
    ax3.set_ylabel("Count")
    st.pyplot(fig3)
    st.caption("Errors should be centered on zero and roughly bell-shaped.")
