# linear-regression-ml-app

A Streamlit app for **Linear Regression**. Linear Regression: 3D fitted plane with the data, residual plot and residual histogram.

Inputs: **Weight (g)** and **Size (cm)**. Built-in synthetic fruit dataset, or upload your own CSV.

## Features

- 3D fitted plane with train/test points and your input
- Fitted equation in original units
- R², MAE and RMSE on the test set
- Residual scatter plot and histogram

## Run it

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Opens at http://localhost:8501. If port 8501 is busy: `streamlit run app.py --server.port 8502`.

## Using your own data

Upload a CSV in the sidebar with columns `weight`, `size` plus a numeric target column such as `price` (a `label` column is optional and ignored). See `sample_data.csv` for an example.

## Project structure

```
linear-regression-ml-app/
├── app.py            # the Streamlit app
├── common.py         # data loading and plotting helpers
├── sample_data.csv   # example CSV to upload
└── requirements.txt
```

## Notes

- Data is split 80/20 by default (adjustable); metrics are measured on the test set.
- The demo dataset is synthetic, for learning and demonstration.

Python · Streamlit · scikit-learn · pandas · NumPy · Matplotlib
