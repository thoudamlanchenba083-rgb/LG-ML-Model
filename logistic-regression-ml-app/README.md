# logistic-regression-ml-app

A Streamlit app for **Logistic Regression**. Logistic Regression: probability heatmap with the 50% boundary, coefficient bars and probability curves along each feature.

Inputs: **Weight (g)** and **Size (cm)**. Built-in synthetic fruit dataset, or upload your own CSV.

## Features

- Probability heatmap per class with the 50% boundary
- Coefficient bar chart
- Probability curves sliding weight or size
- Controls: C (regularization), class to inspect, test split

## Run it

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Opens at http://localhost:8501. If port 8501 is busy: `streamlit run app.py --server.port 8502`.

## Using your own data

Upload a CSV in the sidebar with columns `weight`, `size` plus a `label` column (classification). See `sample_data.csv` for an example.

## Project structure

```
logistic-regression-ml-app/
├── app.py            # the Streamlit app
├── common.py         # data loading and plotting helpers
├── sample_data.csv   # example CSV to upload
└── requirements.txt
```

## Notes

- Data is split 80/20 by default (adjustable); metrics are measured on the test set.
- The demo dataset is synthetic, for learning and demonstration.

Python · Streamlit · scikit-learn · pandas · NumPy · Matplotlib
