"""Page 2: Logistic Regression, probability landscape."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import common as cm

st.set_page_config(page_title="Logistic Regression", page_icon="📈", layout="wide")
st.title("📈 Logistic Regression: the probability landscape")
st.caption("Logistic regression turns a weighted sum of weight and size into a probability for each class.")

df = cm.load_data("logreg")
X, y = cm.classification_data(df)

st.sidebar.header("⚙️ Settings")
C = st.sidebar.select_slider("C (inverse regularization strength)", options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)
weight, size = cm.sidebar_inputs(df)

X_train, X_test, y_train, y_test, scaler = cm.split_scale(X, y, test_size, stratify=True)
model = LogisticRegression(C=C, max_iter=1000).fit(scaler.transform(X_train), y_train)
classes = list(model.classes_)
colors = cm.class_colors(classes)

sel = st.sidebar.selectbox("Class to inspect", classes)
ci = classes.index(sel)

q = scaler.transform(np.array([[weight, size]]))
proba = model.predict_proba(q)[0]
pred = model.predict(q)[0]
acc = accuracy_score(y_test, model.predict(scaler.transform(X_test)))
st.success(f"**Prediction: {pred}** ({proba.max():.1%} probability)   |   test accuracy: {acc:.1%}")

left, right = st.columns([3, 2])

# ------------------------- 1) probability heatmap for one class
with left:
    st.subheader(f"1) Probability of “{sel}” everywhere")
    gx, gy, grid, log_x = cm.make_grid(X)
    P = model.predict_proba(scaler.transform(grid))[:, ci].reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    mesh = ax.pcolormesh(gx, gy, P, shading="auto", cmap="RdYlBu_r", vmin=0, vmax=1)
    ax.contour(gx, gy, P, levels=[0.5], colors="black", linewidths=1.5)
    other = y_train != sel
    ax.scatter(X_train[other, 0], X_train[other, 1], s=12, color="gray", alpha=0.6, label="other classes")
    ax.scatter(X_train[~other, 0], X_train[~other, 1], s=20, color="white", edgecolors="black",
               linewidths=0.6, label=sel)
    ax.scatter(weight, size, marker="*", s=380, c="red", edgecolors="black", zorder=5, label="Your input")
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel("Weight (g)")
    ax.set_ylabel("Size (cm)")
    ax.legend(fontsize=8, loc="upper left")
    fig.colorbar(mesh, ax=ax, label=f"P({sel})")
    st.pyplot(fig)
    st.caption("The black line is where the probability is 50%. Logistic regression boundaries are always smooth curves/lines.")

# ----------------------------------------------- 2) coefficients
with right:
    st.subheader("2) What the model learned")
    coef = model.coef_
    rows = classes if coef.shape[0] > 1 else [classes[1]]
    fig2, ax2 = plt.subplots(figsize=(5.5, 4))
    xs = np.arange(len(rows))
    ax2.bar(xs - 0.2, coef[:, 0], 0.4, label="weight")
    ax2.bar(xs + 0.2, coef[:, 1], 0.4, label="size")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(rows, rotation=30)
    ax2.set_ylabel("Coefficient (standardized)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, axis="y")
    st.pyplot(fig2)
    st.caption("Positive bar: a higher value of that feature pushes toward the class. Negative: pushes away.")
    st.write("Probabilities for your input")
    st.bar_chart(pd.Series(proba, index=classes, name="probability"))

# ------------------------------------ 3) S-curves along each feature
st.subheader("3) Probability curves along each feature")
ws, log_w = cm.weight_axis(X)
ss = cm.size_axis(X)
pw = model.predict_proba(scaler.transform(np.c_[ws, np.full_like(ws, size)]))
ps = model.predict_proba(scaler.transform(np.c_[np.full_like(ss, weight), ss]))
fig3, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
for i, c in enumerate(classes):
    a1.plot(ws, pw[:, i], color=colors[c], label=c)
    a1.scatter([weight], [proba[i]], color=colors[c], edgecolors="black", zorder=5)
    a2.plot(ss, ps[:, i], color=colors[c], label=c)
    a2.scatter([size], [proba[i]], color=colors[c], edgecolors="black", zorder=5)
a1.axvline(weight, color="red", ls="--")
a2.axvline(size, color="red", ls="--")
if log_w:
    a1.set_xscale("log")
a1.set_xlabel(f"Weight (g), size fixed at {size:g}")
a2.set_xlabel(f"Size (cm), weight fixed at {weight:g}")
for a in (a1, a2):
    a.set_ylabel("Probability")
    a.set_ylim(-0.02, 1.02)
    a.grid(alpha=0.3)
a1.legend(fontsize=8, ncol=2)
st.pyplot(fig3)
st.caption("Each curve is the probability of one class as you slide one feature while the other stays at your input. "
           "The dots are your input's current probabilities.")
