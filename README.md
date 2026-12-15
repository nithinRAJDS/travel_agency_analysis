# My Travel Planner

A MakeMyTrip-inspired tourism recommendation and analytics application built with Streamlit and Scikit-Learn.

## Repository Structure
```text
my-travel-planner/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── city.csv
│   ├── continent.csv
│   ├── country.csv
│   ├── item.csv
│   ├── mode.csv
│   ├── region.csv
│   ├── transaction.csv
│   ├── type.csv
│   └── user.csv
├── app.py
├── requirements.txt
└── README.md
```

## Deployment Steps (Git + Streamlit Community Cloud)
1. Place all 9 CSV datasets into the `data/` directory.
2. Push this folder to a GitHub repository (e.g. `my-travel-planner`).
3. Visit https://share.streamlit.io, click **New app**, select your repository, set **Main file path** to `app.py`, and click **Deploy**.
