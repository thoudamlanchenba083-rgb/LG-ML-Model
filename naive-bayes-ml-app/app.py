"""Page 3: Naive Bayes, the bell curves and the Bayes calculation."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

import common as cm

st.set_page_config(page_title="Naive Bayes", page_icon="🔔", layout="wide")
st.title("🔔 Naive Bayes: bell curves and Bayes' rule")
st.caption("Gaussian Naive Bayes learns one bell curve per class and per feature, then multiplies the evidence together.")

df = cm.load_data("nb")
X, y = cm.classification_data(df)

st.sidebar.header("⚙️ Settings")
vs = st.sidebar.select_slider("Variance smoothing", options=[1e-9, 1e-7, 1e-5, 1e-3, 1e-1], value=1e-9,
                              format_func=lambda v: f"{v:g}")
test_size = st.sidebar.slider("Test split", 0.1, 0.5, 0.2, 0.05)
weight, size = cm.sidebar_inputs(df)

X_train, X_test, y_train, y_test, scaler = cm.split_scale(X, y, test_size, stratify=True)
model = GaussianNB(var_smoothing=vs).fit(scaler.transform(X_train), y_train)
classes = list(model.classes_)
colors = cm.class_colors(classes)

# bell-curve parameters in original units
mu = model.theta_ * scaler.scale_ + scaler.mean_
sd = np.sqrt(model.var_) * scaler.scale_
prior = model.class_prior_


def log_norm(x, m, s):
    return -0.5 * np.log(2 * np.pi * s ** 2) - (x - m) ** 2 / (2 * s ** 2)


lw = log_norm(weight, mu[:, 0], sd[:, 0])
ls = log_norm(size, mu[:, 1], sd[:, 1])
logjoint = np.log(prior) + lw + ls
post = np.exp(logjoint - logjoint.max())
post /= post.sum()
pred = classes[int(np.argmax(post))]
acc = accuracy_score(y_test, model.predict(scaler.transform(X_test)))
matches = np.allclose(post, model.predict_proba(scaler.transform([[weight, size]]))[0], atol=1e-6)

st.success(f"**Prediction: {pred}** ({post.max():.1%} probability)   |   test accuracy: {acc:.1%}")

# ----------------------------------------------- 1) bell curves
st.subheader("1) One bell curve per class and feature")
ws, log_w = cm.weight_axis(X, 800)
ss = cm.size_axis(X, 400)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
for i, c in enumerate(classes):
    cw = np.exp(-((ws - mu[i, 0]) ** 2) / (2 * sd[i, 0] ** 2))
    cs = np.exp(-((ss - mu[i, 1]) ** 2) / (2 * sd[i, 1] ** 2))
    a1.plot(ws, cw, color=colors[c], label=c)
    a1.fill_between(ws, cw, color=colors[c], alpha=0.15)
    a2.plot(ss, cs, color=colors[c], label=c)
    a2.fill_between(ss, cs, color=colors[c], alpha=0.15)
    a1.scatter([weight], [np.exp(-((weight - mu[i, 0]) ** 2) / (2 * sd[i, 0] ** 2))],
               color=colors[c], edgecolors="black", zorder=5)
    a2.scatter([size], [np.exp(-((size - mu[i, 1]) ** 2) / (2 * sd[i, 1] ** 2))],
               color=colors[c], edgecolors="black", zorder=5)
a1.axvline(weight, color="red", ls="--", label="Your input")
a2.axvline(size, color="red", ls="--")
if log_w:
    a1.set_xscale("log")
a1.set_xlabel("Weight (g)")
a2.set_xlabel("Size (cm)")
for a in (a1, a2):
    a.set_ylabel("Relative likelihood (peak = 1)")
    a.set_ylim(0, 1.08)
    a.grid(alpha=0.3)
a1.legend(fontsize=8, ncol=2)
st.pyplot(fig)
st.caption("Each class is summarized by a mean and spread per feature. Curves are rescaled to peak at 1 so narrow and "
           "wide classes can be compared. The dots show how well your input fits each class.")

# ----------------------------------------- 2) Bayes calculation
left, right = st.columns([3, 2])
with left:
    st.subheader("2) The Bayes calculation for your input")
    st.latex(r"P(\text{class}\mid w,s)\;\propto\;P(\text{class})\times P(w\mid\text{class})\times P(s\mid\text{class})")
    tbl = pd.DataFrame({
        "prior": [f"{v:.3f}" for v in prior],
        "P(weight | class)": [f"{np.exp(v):.3e}" for v in lw],
        "P(size | class)": [f"{np.exp(v):.3e}" for v in ls],
        "prior × likelihoods": [f"{np.exp(v):.3e}" for v in logjoint],
        "posterior": [f"{v:.1%}" for v in post],
    }, index=classes)
    st.dataframe(tbl)
    st.caption("“Naive” = weight and size are treated as independent, so their likelihoods are simply multiplied. "
               "The posterior is each product divided by the sum over all classes."
               + (" ✓ Matches scikit-learn's predict_proba." if matches else ""))
with right:
    st.subheader("3) Posterior probability")
    st.bar_chart(pd.Series(post, index=classes, name="posterior"))

# ------------------------------------- 3) learned parameters
st.subheader("4) What the model learned")
st.dataframe(pd.DataFrame({
    "prior": prior.round(3),
    "weight mean": mu[:, 0].round(2), "weight std": sd[:, 0].round(2),
    "size mean": mu[:, 1].round(2), "size std": sd[:, 1].round(2),
}, index=classes))
