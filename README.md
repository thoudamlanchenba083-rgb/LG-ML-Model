# LG-ML-Model

An interactive **Streamlit dashboard** for machine-learning predictions from two inputs: **Weight (g)** and **Size (cm)**.
It supports five models (KNN, Logistic Regression, Naive Bayes and Linear Regression) for both classification and regression.

## Screenshots

**Dashboard overview: inputs, prediction, class probabilities and decision regions (KNN Classifier)**

![Dashboard overview](screenshots/dashboard-overview.png)

**Nearest neighbors table and result tabs**

![Nearest neighbors table](screenshots/neighbors-table.png)

## Features

| Type | Model | Predicts |
|---|---|---|
| Classification | KNN Classifier | a label (e.g. Apple, Orange) |
| Classification | Logistic Regression | a label, with a coefficients table |
| Classification | Naive Bayes (Gaussian) | a label, with per-class means, spreads and priors |
| Regression | KNN Regressor | a number (e.g. price), averaged from the k nearest neighbors |
| Regression | Linear Regression | a number, with the fitted equation shown |

- Two inputs: **Weight** and **Size**. The prediction updates instantly.
- Sidebar controls: model, `k`, neighbor weighting, distance metric, logistic `C`, Naive Bayes variance smoothing, test split.
- Classifiers show colored **decision regions**, class probabilities and test accuracy.
- Regressors show **R², MAE, RMSE** and an actual-vs-predicted chart.
- Tabs: **Neighbors / Coefficients**, **Test results**, **Compare models**, **Dataset**.
- Built-in demo dataset (fruit), or upload your own CSV.

## Pages (one visualization per algorithm)

Besides the main dashboard (home page), the sidebar lists four pages. Each one visualizes its model in a different way:

| Page | Model | Visualization |
|---|---|---|
| **1 KNN** | KNN (classifier or regressor) | Zoomed neighborhood with the k-th-neighbor circle, the vote (or average), and a train/test curve for choosing k |
| **2 Logistic Regression** | Logistic Regression | Probability heatmap with the 50% boundary, coefficient bars, and probability curves along each feature |
| **3 Naive Bayes** | Gaussian Naive Bayes | Bell curves per class and feature, plus the step-by-step Bayes calculation table |
| **4 Linear Regression** | Linear Regression | 3D fitted plane with the data, residual plot and residual histogram |

Every page has the same two inputs (**Weight** and **Size**) in the sidebar and can use the demo data or your own CSV.

## Project structure

```
LG-ML-Model/
├── knn_dashboard.py    # main dashboard (home page, all models)
├── common.py           # shared data/helpers for the pages
├── pages/
│   ├── 1_KNN.py
│   ├── 2_Logistic_Regression.py
│   ├── 3_Naive_Bayes.py
│   └── 4_Linear_Regression.py
├── sample_data.csv     # example CSV you can upload in the app
├── requirements.txt    # Python dependencies
├── screenshots/        # images used in this README
└── README.md
```

## How to start the Streamlit app

### 1. Prerequisites
- **Python 3.9+** (tested on Python 3.12). Check with `python --version`.
- **Git** (only needed to clone the repo).

### 2. Get the code
```powershell
git clone https://github.com/thoudamlanchenba083-rgb/LG-ML-Model.git
cd LG-ML-Model
```

### 3. (Recommended) Create a virtual environment
```powershell
python -m venv venv
venv\Scripts\activate
```
On macOS/Linux use `source venv/bin/activate` instead.

### 4. Install the dependencies
```powershell
pip install -r requirements.txt
```
or manually:
```powershell
pip install streamlit scikit-learn pandas numpy matplotlib
```

### 5. Run the app
```powershell
streamlit run knn_dashboard.py
```
- If Streamlit asks for an **email** on the first run, leave it blank and press **Enter**.
- Your browser opens the dashboard at **http://localhost:8501**. If it doesn't, copy that address into your browser.

### 6. Stop the app
Click in the terminal and press **Ctrl + C**.

## Using the dashboard

1. Choose a **Model** in the sidebar.
2. Adjust the model settings (k, weighting, metric, C, test split).
3. Enter **Weight (g)** and **Size (cm)** in the Input panel.
4. Read the prediction, the probabilities or metrics, and the chart.
5. Use the tabs to inspect neighbors/coefficients, test results, a model comparison, and the dataset.

## Using your own data (CSV upload)

Click **Upload** in the sidebar and choose a CSV file with these columns:

| Column | Required | Purpose |
|---|---|---|
| `weight` | yes | numeric input feature |
| `size` | yes | numeric input feature |
| `label` | for classification | category to predict |
| any numeric column (e.g. `price`) | for regression | number to predict |

The app only offers the models your data supports. An example is in `sample_data.csv`:

```csv
weight,size,label,price
146.8,7.7,Apple,20.16
151.8,6.7,Apple,17.25
```

## Notes

- Features are standardized (`StandardScaler`) before training. Weight is on a much larger scale than size and would otherwise dominate the KNN distance.
- Data is split into train/test sets (default 80/20). Accuracy and R² are measured on the **test** set.
- Weight is plotted on a **log scale** in the decision-region chart because the demo classes span a wide range.
- The demo dataset is synthetic, so it is meant for learning and demonstration.

## Troubleshooting

| Problem | Fix |
|---|---|
| `cd : Cannot find path ...` | Run the command from the folder that contains `knn_dashboard.py` (`cd` into it first). |
| `streamlit` is not recognized | Use `python -m streamlit run knn_dashboard.py`. |
| `pip` is not recognized | Use `python -m pip install -r requirements.txt`. |
| `TypeError: only integer scalar arrays can be converted to a scalar index` | Update to the latest `knn_dashboard.py`. This was a pandas/pyarrow issue that is already fixed. |
| VS Code shows "Import could not be resolved" | VS Code is using a different Python. Press `Ctrl+Shift+P`, then **Python: Select Interpreter**, and pick the one where you installed the packages. |
| Port 8501 already in use | Run `streamlit run knn_dashboard.py --server.port 8502`. |

## Tech stack

Python · Streamlit · scikit-learn · pandas · NumPy · Matplotlib
