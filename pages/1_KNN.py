"""Page 1: KNN, the neighborhood view."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Circle
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

import common as cm

st.set_page_config(page_title="KNN: neighborhood view", page_icon="📍", layout="wide")
st.title("📍 K-Nearest Neighbors: the neighborhood view")
st.caption("KNN has no equation. It looks at the k closest training points and lets them vote (or averages them).")

df = cm.load_data("knn")
has_label = "label" in df.columns
targets = cm.numeric_targets(df)
modes = (["Classification"] if has_label else []) + (["Regression"] if targets else [])
if not modes:
    st.error("CSV needs a 'label' column or a numeric target column such as 'price'.")
    st.stop()

st.sidebar.header("⚙️ Settings")
mode = st.sidebar.radio("Task", modes, horizontal=True) if len(modes) > 1 else modes[0]
is_clf = mode == "Classification"
target_col = "label"
if not is_clf:
    target_col = st.sidebar.selectbox("Target to predict", targets) if len(targets) > 1 else targets[0]
k = st.sidebar.slider("Number of neighbors (k)", 1, 25, 5)
weighting = st.sidebar.radio("Neighbor weighting", ["uniform", "distance"])
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)
weight, size = cm.sidebar_inputs(df)

if is_clf:
    X, y = cm.classification_data(df)
else:
    X, y = cm.regression_data(df, target_col)
X_train, X_test, y_train, y_test, scaler = cm.split_scale(X, y, test_size, stratify=is_clf)
Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)
k = min(k, len(X_train))


def make_model(kk):
    cls = KNeighborsClassifier if is_clf else KNeighborsRegressor
    return cls(n_neighbors=kk, weights=weighting)


model = make_model(k).fit(Xtr, y_train)
q = scaler.transform(np.array([[weight, size]]))
pred = model.predict(q)[0]
dist, idx = model.kneighbors(q, n_neighbors=k)
d, nn_idx = dist[0], idx[0]
nn = Xtr[nn_idx]
r = float(d.max())

# ------------------------------------------------------------ summary
if is_clf:
    st.success(f"**Prediction: {pred}**   |   test accuracy: {accuracy_score(y_test, model.predict(Xte)):.1%}")
else:
    p_te = model.predict(Xte)
    rmse = float(np.sqrt(mean_squared_error(y_test, p_te)))
    st.success(f"**Predicted {target_col}: {pred:,.2f}**   |   test R²: {r2_score(y_test, p_te):.3f}   |   test RMSE: {rmse:.2f}")

left, right = st.columns([3, 2])

# ------------------------------------- 1) neighborhood in scaled space
with left:
    st.subheader("1) Your input and its neighborhood")
    fig, ax = plt.subplots(figsize=(7, 6))
    if is_clf:
        colors = cm.class_colors(sorted(set(y_train)))
        for c, col in colors.items():
            m = y_train == c
            ax.scatter(Xtr[m, 0], Xtr[m, 1], s=18, color=col, alpha=0.6, label=c)
    else:
        sc = ax.scatter(Xtr[:, 0], Xtr[:, 1], c=y_train, cmap="viridis", s=18, alpha=0.7)
        fig.colorbar(sc, ax=ax, label=target_col)
    ax.add_patch(Circle(q[0], r, fill=False, ls="--", ec="red", lw=1.6))
    for p in nn:
        ax.plot([q[0, 0], p[0]], [q[0, 1], p[1]], color="gray", lw=0.8, zorder=1)
    ax.scatter(nn[:, 0], nn[:, 1], s=130, facecolors="none", edgecolors="black", linewidths=1.6,
               zorder=4, label=f"{k} nearest")
    ax.scatter(q[0, 0], q[0, 1], marker="*", s=380, c="red", edgecolors="black", zorder=5, label="Your input")
    lim = max(1.6 * r, 0.25)
    ax.set_xlim(q[0, 0] - lim, q[0, 0] + lim)
    ax.set_ylim(q[0, 1] - lim, q[0, 1] + lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Weight (standardized)")
    ax.set_ylabel("Size (standardized)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    st.pyplot(fig)
    st.caption("Zoomed into the neighborhood. The dashed circle reaches the k-th nearest neighbor. "
               "Axes are standardized so distances are fair between weight and size.")

# ------------------------------------------------------ 2) the vote
with right:
    if is_clf:
        st.subheader("2) The vote")
        share = pd.Series(model.predict_proba(q)[0], index=model.classes_, name="vote share")
        st.bar_chart(share)
        st.caption("Share of the neighbors' vote for each class"
                   + (" (closer neighbors count more)." if weighting == "distance" else "."))
    else:
        st.subheader("2) The average")
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        ax2.bar(range(1, k + 1), y_train[nn_idx], color="steelblue")
        ax2.axhline(pred, color="red", ls="--", label=f"prediction = {pred:,.2f}")
        ax2.set_xlabel("Neighbor (1 = closest)")
        ax2.set_ylabel(target_col)
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3, axis="y")
        st.pyplot(fig2)
        st.caption("The prediction is the "
                   + ("distance-weighted " if weighting == "distance" else "")
                   + "average of the neighbors' values.")
    st.write("Neighbors")
    st.dataframe(pd.DataFrame({
        "weight": X_train[nn_idx, 0].round(2), "size": X_train[nn_idx, 1].round(2),
        target_col: y_train[nn_idx], "distance": d.round(3),
    }))

# ------------------------------------------------- 3) choosing k
st.subheader("3) Choosing k")
ks = list(range(1, min(30, len(X_train)) + 1))
tr_s, te_s = [], []
for kk in ks:
    m = make_model(kk).fit(Xtr, y_train)
    if is_clf:
        tr_s.append(accuracy_score(y_train, m.predict(Xtr)))
        te_s.append(accuracy_score(y_test, m.predict(Xte)))
    else:
        tr_s.append(float(np.sqrt(mean_squared_error(y_train, m.predict(Xtr)))))
        te_s.append(float(np.sqrt(mean_squared_error(y_test, m.predict(Xte)))))
fig3, ax3 = plt.subplots(figsize=(9, 3.5))
ax3.plot(ks, tr_s, marker="o", ms=3, label="train")
ax3.plot(ks, te_s, marker="o", ms=3, label="test")
ax3.axvline(k, color="red", ls="--", label=f"current k = {k}")
ax3.set_xlabel("k")
ax3.set_ylabel("Accuracy (higher is better)" if is_clf else "RMSE (lower is better)")
ax3.grid(alpha=0.3)
ax3.legend(fontsize=8)
st.pyplot(fig3)
st.caption("Small k fits the training data closely (can overfit); large k smooths too much. "
           "Look for the k where the test curve is best.")
