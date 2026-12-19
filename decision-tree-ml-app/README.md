# decision-tree-ml-app

A Streamlit app for **Decision Trees** (classifier and regressor): the tree diagram, decision regions, the path your input takes, feature importance, and a train/test curve for choosing the depth.

Inputs: **Weight (g)** and **Size (cm)**. Built-in synthetic fruit dataset, or upload your own CSV.

## Features

- Tree diagram with split questions
- Decision regions plot with your input marked
- Step-by-step path taken by your input
- Feature importance and full text rules
- Controls: max depth, min samples per leaf, split criterion, test split

## Run it

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to GitHub.
2. Go to https://share.streamlit.io, click **New app**, pick the repo and set the main file to `decision-tree-ml-app/app.py` (or `app.py` if it is the repo root).
3. Deploy. Dependencies come from `requirements.txt`.

## Using your own data

Upload a CSV with columns `weight`, `size` plus `label` (classification) and/or a numeric column such as `price` (regression). See `sample_data.csv`.

## Project structure

```
decision-tree-ml-app/
├── app.py
├── common.py
├── sample_data.csv
└── requirements.txt
```

Python · Streamlit · scikit-learn · pandas · NumPy · Matplotlib
