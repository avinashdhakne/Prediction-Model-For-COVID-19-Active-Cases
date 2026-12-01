# COVID-19 Active Case Prediction with SIR + Machine Learning

Predict India's COVID-19 active cases by combining the classical **SIR epidemiological model** with **machine learning** forecasts of transmission (`β`) and recovery (`γ`) rates.

Built with Python · Jupyter · scikit-learn · SciPy · Plotly

[![Python](https://img.shields.io/badge/Python-3.7%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)

---

## Why this project

Traditional SIR models assume fixed infection and recovery rates. Real epidemics change as behaviour, policy, and healthcare capacity shift. This project treats `β` and `γ` as **time-varying signals**, learns their near-term dynamics with ML models, then feeds those forecasts back into the SIR equations to predict active cases.

It is a practical demonstration of:

- epidemiological modelling (compartmental SIR)
- feature engineering from public health time series
- comparative ML for regression (Linear, Polynomial, Decision Tree, Random Forest)
- numerical integration (Euler method / `scipy.odeint`)
- model evaluation with R² against held-out real case counts

---

## Highlights for recruiters

| Focus | What you'll see in the repo |
| --- | --- |
| Problem framing | Forecast active infections, not just cumulative totals |
| Hybrid modelling | Physics-inspired SIR + data-driven parameter prediction |
| Model comparison | Four ML approaches benchmarked under the same pipeline |
| Evaluation | R² against real India case data (Jan 2020 – Jul 2021) |
| Communication | Clear notebooks, charts, and supporting PDF reports |

**Best observed validation result (held-out window):** Polynomial Regression hybrid — **R² ≈ 0.98**

---

## How it works

```text
India daily case CSV
        │
        ▼
Derive compartments
  S = N − confirmed
  I = confirmed − recovered − deceased
  R = recovered + deceased
        │
        ▼
Estimate daily β (transmission) and γ (recovery)
        │
        ▼
Train ML models to forecast future β, γ
        │
        ▼
Integrate SIR dynamics (Euler / odeint)
        │
        ▼
Predicted active cases (I) + R² vs actuals
```

### Core ideas

- **S / I / R** — Susceptible, Infected (active), Removed (recovered + deceased)
- **β** — average effective contacts that cause infection per unit time
- **γ** — recovery/removal rate; roughly related to infectious period
- **R₀ ≈ β / γ** — basic reproduction number under simple assumptions
- **Population N** — set to India's population used in the notebooks (`1,370,508,600`)

---

## Repository map

| File | Purpose |
| --- | --- |
| `SIR_model_skeleton.ipynb` | Minimal toy SIR simulation (fixed β, γ) |
| `Simple_SIR_model.ipynb` | Classical SIR on real India data (mean β, γ) |
| `SIR_Linear_Polynomial_Regression.ipynb` | SIR + Linear / Polynomial Regression for β, γ |
| `SIR_Decision_tree_Random_Forest.ipynb` | SIR + Decision Tree / Random Forest for β, γ |
| `SIR_final_results.ipynb` | End-to-end comparison + Plotly future forecasts |
| `case_time_series (1).csv` | India COVID daily case time series used by most notebooks |
| `docs/` | Project report PDFs |

**Suggested reading order:** skeleton → simple SIR → linear/polynomial → tree/forest → final results.

---

## Dataset

- **Source:** India COVID-19 case time series (originally from [covid19india.org](https://www.covid19india.org/) / related CSV API)
- **Local file:** `case_time_series (1).csv`
- **Shape in experiments:** 534 rows × 8 columns (approx. **30 Jan 2020 → 16 Jul 2021**)
- **Key columns:** `Date`, `Date_YMD`, `Daily/Total Confirmed`, `Daily/Total Recovered`, `Daily/Total Deceased`

`SIR_final_results.ipynb` can also pull a live CSV URL; the archived local CSV keeps historical runs reproducible.

---

## Models and results

All hybrid models follow the same idea: predict upcoming `β` / `γ`, then simulate SIR to get active cases `I(t)`.

| Approach | Idea | Approx. R² (validation) |
| --- | --- | ---: |
| Classical SIR | Use recent mean β, γ; integrate forward | **-1.22** |
| Linear Regression + SIR | Learn linear mapping of β, γ into the future | **0.30** |
| Polynomial Regression + SIR | High-order polynomial features for β, γ | **0.98** |
| Decision Tree + SIR | Non-linear tree regression for β, γ | **0.91** |
| Random Forest + SIR | Ensemble of trees for β, γ | **0.93** |

> Metrics come from the saved notebook outputs on the held-out / comparison windows used in each notebook. Exact splits differ slightly between notebooks (for example, last 200 days with an 80/20 split vs a 30-day forecast horizon in the final notebook).

### Takeaway

Fixed-parameter SIR struggled on this window. Learning time-varying `β` and `γ` — especially with **Polynomial Regression** and **Random Forest** — produced much stronger active-case forecasts.

---

## Tech stack

- **Language:** Python
- **Environment:** Jupyter Notebook / Google Colab
- **Data & numerics:** pandas, NumPy, SciPy
- **Machine learning:** scikit-learn  
  (`LinearRegression`, `PolynomialFeatures`, `DecisionTreeRegressor`, `RandomForestRegressor`)
- **Visualisation:** Matplotlib, Plotly
- **Evaluation:** `sklearn.metrics.r2_score`

---

## Quick start

### Option A — Google Colab (matches original workflow)

1. Open any notebook in [Google Colab](https://colab.research.google.com/).
2. Upload `case_time_series (1).csv` when prompted (`files.upload()`).
3. Run cells top to bottom.

### Option B — Local Jupyter

```bash
git clone https://github.com/avinashdhakne/Prediction-Model-For-COVID-19-Active-Cases.git
cd Prediction-Model-For-COVID-19-Active-Cases

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

Then open a notebook and run cells in order. If a notebook expects Colab upload, point `pd.read_csv(...)` at the local CSV instead.

---

## Project structure at a glance

```text
Prediction-Model-For-COVID-19-Active-Cases/
├── README.md
├── requirements.txt
├── case_time_series (1).csv
├── SIR_model_skeleton.ipynb
├── Simple_SIR_model.ipynb
├── SIR_Linear_Polynomial_Regression.ipynb
├── SIR_Decision_tree_Random_Forest.ipynb
├── SIR_final_results.ipynb
└── docs/
    ├── MACHINE_LEARNING_MODEL_FOR_COVID-19.pdf
    └── Prediction_Model_For_COVID-19_Active_Cases_and_Assistant.pdf
```

---

## Skills demonstrated

- Time-series feature construction for epidemiological parameters
- Train / test style evaluation without shuffling temporal order
- Comparative modelling and honest baseline reporting
- Numerical simulation of differential systems
- Notebook-based experimentation and result visualisation
- Translating a public-health forecasting problem into an ML pipeline

---

## Limitations (good to know)

- India-level aggregate data; no state / age / mobility stratification
- High-degree polynomial features can overfit; strong R² should be interpreted carefully
- Live data API used in `SIR_final_results.ipynb` may change or disappear over time
- Research / educational forecasting prototype — not a clinical or policy decision system

---

## Further reading in this repo

- [`docs/MACHINE_LEARNING_MODEL_FOR_COVID-19.pdf`](docs/MACHINE_LEARNING_MODEL_FOR_COVID-19.pdf)
- [`docs/Prediction_Model_For_COVID-19_Active_Cases_and_Assistant.pdf`](docs/Prediction_Model_For_COVID-19_Active_Cases_and_Assistant.pdf)

---

## Author

**Avinash Dhakne**  
GitHub: [@avinashdhakne](https://github.com/avinashdhakne)

<!-- Optional: add LinkedIn / portfolio / email after you confirm -->

---

## License

No license file is currently attached to the repository. If you want others to reuse the work freely, consider adding an **MIT** (or similar) `LICENSE` file.

---

*If you found this useful, a star on the repo is appreciated.*
