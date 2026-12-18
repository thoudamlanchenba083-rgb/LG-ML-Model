# knn-ml-app

A Streamlit app for **KNN**. K-Nearest Neighbors (classifier and regressor): neighborhood view, the vote/average, and a train/test curve for choosing k.

Inputs: **Weight (g)** and **Size (cm)**. Built-in synthetic fruit dataset, or upload your own CSV.

## Features

- Zoomed neighborhood plot with the k-th-neighbor circle
- The neighbors' vote (classification) or average (regression)
- Train vs test curve to help choose k
- Controls: k, neighbor weighting, test split

## Run it

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Opens at http://localhost:8501. If port 8501 is busy: `streamlit run app.py --server.port 8502`.

## Using your own data

Upload a CSV in the sidebar with columns `weight`, `size` plus `label` (classification) and/or a numeric column such as `price` (regression). See `sample_data.csv` for an example.

## Project structure

```
knn-ml-app/
├── app.py            # the Streamlit app
├── common.py         # data loading and plotting helpers
├── sample_data.csv   # example CSV to upload
└── requirements.txt
```

## Notes

- Data is split 80/20 by default (adjustable); metrics are measured on the test set.
- The demo dataset is synthetic, for learning and demonstration.

Python · Streamlit · scikit-learn · pandas · NumPy · Matplotlib
