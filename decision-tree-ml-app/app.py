"""Page: Decision Tree, the question-asking view."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.colors import ListedColormap
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

import common as cm

st.set_page_config(page_title="Decision Tree", page_icon="🌳", layout="wide")
st.title("🌳 Decision Tree: the question-asking view")
st.caption("A decision tree asks a series of yes/no questions about the features until it reaches a leaf that gives the answer.")

df = cm.load_data("dt")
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
max_depth = st.sidebar.slider("Max depth", 1, 12, 3)
min_leaf = st.sidebar.slider("Min samples per leaf", 1, 30, 1)
criterion = st.sidebar.selectbox(
    "Split criterion", ["gini", "entropy"] if is_clf else ["squared_error", "absolute_error"]
)
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)
weight, size = cm.sidebar_inputs(df)

if is_clf:
    X, y = cm.classification_data(df)
else:
    X, y = cm.regression_data(df, target_col)
# Trees don't need scaling, so splits stay in the original units (g, cm).
X_train, X_test, y_train, y_test, _ = cm.split_scale(X, y, test_size, stratify=is_clf)
FEATURES = ["weight", "size"]


def make_model(depth):
    if is_clf:
        return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_leaf,
                                      criterion=criterion, random_state=42)
    return DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf,
                                 criterion=criterion, random_state=42)


model = make_model(max_depth).fit(X_train, y_train)
q = np.array([[weight, size]])
pred = model.predict(q)[0]
tree = model.tree_

# ------------------------------------------------------------ summary
if is_clf:
    acc = accuracy_score(y_test, model.predict(X_test))
    conf = model.predict_proba(q)[0].max()
    st.success(f"**Prediction: {pred}** ({conf:.1%} of the leaf)   |   test accuracy: {acc:.1%}"
               f"   |   depth {model.get_depth()}, {model.get_n_leaves()} leaves")
else:
    p_te = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, p_te)))
    st.success(f"**Predicted {target_col}: {pred:,.2f}**   |   test R²: {r2_score(y_test, p_te):.3f}"
               f"   |   test RMSE: {rmse:.2f}   |   depth {model.get_depth()}, {model.get_n_leaves()} leaves")

# ------------------------------------------------- 1) the tree itself
st.subheader("1) The tree")
shown_depth = min(model.get_depth(), 4)
fig, ax = plt.subplots(figsize=(max(10, 3.2 * 2 ** min(shown_depth, 4)), 2.6 * (shown_depth + 1)))
plot_tree(model, feature_names=FEATURES,
          class_names=[str(c) for c in model.classes_] if is_clf else None,
          filled=True, rounded=True, impurity=False, proportion=False,
          max_depth=shown_depth, fontsize=8, ax=ax)
st.pyplot(fig)
st.caption("Each box shows its split question, how many training samples reach it, and the class (or mean value) at that point. "
           "Left = question is True, right = False."
           + (" Only the top 4 levels are drawn; see the rules below for the full tree." if model.get_depth() > 4 else ""))

left, right = st.columns([3, 2])

# ------------------------------------------- 2) decision regions
with left:
    st.subheader("2) Decision regions")
    gx, gy, grid, log_x = cm.make_grid(X, 200)
    Z = model.predict(grid)
    fig2, ax2 = plt.subplots(figsize=(7, 5.5))
    if is_clf:
        classes = list(model.classes_)
        colors = cm.class_colors(classes)
        idx_map = {c: i for i, c in enumerate(classes)}
        Zi = np.vectorize(idx_map.get)(Z).reshape(gx.shape)
        ax2.contourf(gx, gy, Zi, levels=np.arange(-0.5, len(classes), 1),
                     colors=[colors[c] for c in classes], alpha=0.25)
        for c in classes:
            m = y_train == c
            ax2.scatter(X_train[m, 0], X_train[m, 1], s=14, color=colors[c], edgecolors="none", label=c)
    else:
        cs = ax2.contourf(gx, gy, Z.reshape(gx.shape), levels=20, cmap="viridis", alpha=0.6)
        fig2.colorbar(cs, ax=ax2, label=target_col)
        ax2.scatter(X_train[:, 0], X_train[:, 1], s=8, c="black", alpha=0.4)
    ax2.scatter(weight, size, marker="*", s=380, c="red", edgecolors="black", zorder=5, label="Your input")
    if log_x:
        ax2.set_xscale("log")
    ax2.set_xlabel("Weight (g)")
    ax2.set_ylabel("Size (cm)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc="upper left")
    st.pyplot(fig2)
    st.caption("The tree cuts the feature space into rectangles using axis-aligned splits. Each rectangle is one leaf.")

# ------------------------------------ 3) path for your input
with right:
    st.subheader("3) Path taken by your input")
    node_ids = model.decision_path(q).indices
    steps = []
    for n in node_ids:
        if tree.children_left[n] == tree.children_right[n]:  # leaf
            continue
        f = tree.feature[n]
        v = q[0, f]
        t = tree.threshold[n]
        steps.append({
            "question": f"{FEATURES[f]} ≤ {t:.2f}?",
            "your value": round(float(v), 2),
            "answer": "Yes → left" if v <= t else "No → right",
        })
    if steps:
        st.dataframe(pd.DataFrame(steps), hide_index=True)
    else:
        st.info("The tree is a single leaf (no splits).")
    st.caption(f"Ends at a leaf with {int(tree.n_node_samples[node_ids[-1]])} training samples.")

    st.subheader("4) Feature importance")
    imp = pd.Series(model.feature_importances_, index=["Weight", "Size"], name="importance")
    st.bar_chart(imp)
    st.caption("How much each feature reduced impurity across all splits (sums to 1).")

# ---------------------------------------------- 5) choosing depth
st.subheader("5) Choosing the depth")
depths = list(range(1, 16))
tr_s, te_s = [], []
for dd in depths:
    m = make_model(dd).fit(X_train, y_train)
    if is_clf:
        tr_s.append(accuracy_score(y_train, m.predict(X_train)))
        te_s.append(accuracy_score(y_test, m.predict(X_test)))
    else:
        tr_s.append(float(np.sqrt(mean_squared_error(y_train, m.predict(X_train)))))
        te_s.append(float(np.sqrt(mean_squared_error(y_test, m.predict(X_test)))))
fig3, ax3 = plt.subplots(figsize=(9, 3.5))
ax3.plot(depths, tr_s, marker="o", ms=3, label="train")
ax3.plot(depths, te_s, marker="o", ms=3, label="test")
ax3.axvline(max_depth, color="red", ls="--", label=f"current max depth = {max_depth}")
ax3.set_xlabel("Max depth")
ax3.set_ylabel("Accuracy (higher is better)" if is_clf else "RMSE (lower is better)")
ax3.grid(alpha=0.3)
ax3.legend(fontsize=8)
st.pyplot(fig3)
st.caption("Deep trees memorize the training data (train score keeps improving while test stalls or worsens). "
           "Pick a depth where the test curve is best.")

# ---------------------------------------------------- 6) rules
with st.expander("6) The full tree as text rules"):
    st.code(export_text(model, feature_names=FEATURES), language="text")
