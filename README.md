# Sales Forecast

An end-to-end Rossmann store sales forecasting application that combines four
machine-learning regressors with an inverse-RMSPE weighted ensemble. The project
includes a FastAPI backend, JWT-based authentication, a PostgreSQL-backed forecast
history, a responsive vanilla JavaScript frontend, model metrics, and Prometheus
monitoring.

The application allows a user to:

- Sign up and log in to a private forecasting workspace
- Select a Rossmann store and forecast date
- Supply promotion and holiday inputs
- Generate a single ensemble prediction or compare every model
- View model validation metrics
- Review, filter, sort, and download saved forecast history
- Monitor API request metrics with Prometheus

## Table of contents

- [Features](#features)
- [Technology stack](#technology-stack)
- [Project architecture](#project-architecture)
- [Data](#data)
- [Forecasting models](#forecasting-models)
- [Model performance](#model-performance)
- [Requirements](#requirements)
- [Local setup](#local-setup)
- [Environment variables](#environment-variables)
- [Running the application](#running-the-application)
- [API reference](#api-reference)
- [Training and regenerating models](#training-and-regenerating-models)
- [Prometheus and Grafana](#prometheus-and-grafana)
- [Docker](#docker)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)

## Features

### Forecasting

- All-store XGBoost, LightGBM, CatBoost, and Random Forest models
- Inverse-RMSPE weighted ensemble
- Leakage-safe feature engineering shared by training and inference
- Lag features for 7, 14, and 28 days
- Past-only 7-day and 28-day rolling mean and standard deviation
- Promotion, Promo2, competition, calendar, and holiday features
- Store and date range metadata loaded from the processed dataset

### Web application

- Login and signup screen
- Dark and light themes
- Store detail lookup for all 1,115 stores
- Dashboard with model and account activity summaries
- Side-by-side model comparison chart
- Forecast history with search, sorting, and CSV export
- Current metric and prediction visualizations using Chart.js

### Backend and operations

- REST API with interactive Swagger documentation
- Bearer JWT authentication
- SQLAlchemy persistence for users and forecast history
- Prometheus instrumentation exposed as an API metric endpoint
- Docker support for the API
- Docker Compose support for Prometheus and Grafana

## Technology stack

| Area | Technology |
|---|---|
| API | Python 3.13, FastAPI, Uvicorn |
| Machine learning | XGBoost, LightGBM, CatBoost, scikit-learn, Optuna |
| Data | pandas, NumPy |
| Persistence | PostgreSQL, SQLAlchemy |
| Authentication | python-jose, passlib, bcrypt |
| Frontend | HTML, CSS, JavaScript modules, Chart.js |
| Monitoring | Prometheus FastAPI Instrumentator, Prometheus, Grafana |
| Deployment | Docker, Docker Compose |

## Project architecture

```text
Browser
  |
  | HTTP / Bearer JWT
  v
FastAPI application
  |-- Static frontend (frontend/)
  |-- Authentication routes
  |-- Forecast and history routes
  |-- Shared feature builder (ml/features.py)
  |-- Saved joblib model artifacts (ml/artifacts/)
  `-- SQLAlchemy models
           |
           v
       PostgreSQL

Prometheus --> /metrics on the FastAPI application
Grafana --> Prometheus datasource
```

Training and inference use the same 31-feature schema from
[`ml/features.py`](./ml/features.py). Inference reads real store history from the
processed CSV and appends the requested prediction row before building lag and
rolling features, preventing the prediction target from leaking into those features.

## Data

The project uses the Rossmann Store Sales dataset:

- Processed training data: `Data/processed/train_merged_clean.csv`
- Raw training data: `Data/raw/train.csv`
- Raw store data: `Data/raw/store.csv`
- Raw test data: `Data/raw/test.csv`

The processed dataset contains 844,392 rows covering 1,115 stores from
2013-01-01 through 2015-07-31.

The raw `Data/raw/` directory is ignored by Git. Keep the processed CSV in the
repository or restore it before running the application. The API uses this CSV for:

- Store metadata
- Available date range
- Historical sales for lag and rolling features
- Store properties and promotion information

## Forecasting models

Each model is trained on the full 1,115-store dataset rather than separate
store-specific models.

| Model | Training configuration |
|---|---|
| XGBoost | Histogram-based gradient boosting, Optuna-tuned hyperparameters |
| LightGBM | Leaf-wise gradient boosting, Optuna-tuned hyperparameters |
| CatBoost | Ordered boosting implementation, Optuna-tuned hyperparameters |
| Random Forest | 10% bootstrap sampling, Optuna-tuned hyperparameters |
| Ensemble | Weighted sum of all four model predictions |

The ensemble weight for each model is inversely proportional to its validation
RMSPE:

```text
weight(model) = (1 / RMSPE(model)) / sum(1 / RMSPE(all models))
```

Models are persisted with `joblib` under `ml/artifacts/`:

- `xgboost.joblib`
- `lightgbm.joblib`
- `catboost.joblib`
- `random_forest.joblib`
- `ensemble.joblib`
- `model_metrics.json`

## Model performance

The validation split uses the final six weeks of the dataset. The metrics below
come from `ml/artifacts/model_metrics.json`, regenerated by
`python -m ml.save_metrics`.

| Model | MAE | MAPE | RMSPE | R² |
|---|---:|---:|---:|---:|
| Ensemble | €606.35 | 9.26% | 13.37% | 0.9183 |
| XGBoost | €611.00 | 9.32% | 13.37% | 0.9175 |
| LightGBM | €613.38 | 9.38% | 13.44% | 0.9171 |
| CatBoost | €606.47 | 9.30% | 13.51% | 0.9183 |
| Random Forest | €659.86 | 10.06% | 14.66% | 0.9020 |

Evaluation functions calculate:

- **MAE**: mean absolute sales error
- **RMSE**: root mean squared sales error
- **MAPE**: mean absolute percentage error
- **RMSPE**: root mean squared percentage error, with zero-sales rows excluded
- **R²**: coefficient of determination

Optuna tuning minimizes mean RMSPE across three chronological folds. Hyperparameter
search defaults to 30 trials per model and can be changed with `OPTUNA_TRIALS`.

## Requirements

### Native setup

- Windows PowerShell or another Python-compatible shell
- Python 3.13
- PostgreSQL
- An internet connection for the first `pip install`
- A modern browser

### Optional container setup

- Docker Desktop or Docker Engine
- Docker Compose

## Local setup

### 1. Clone and enter the project

```powershell
git clone https://github.com/shaik-raza/sales-forecast.git
cd sales-forecast
```

### 2. Create a virtual environment

```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 3. Create the PostgreSQL database

Using `psql`:

```sql
CREATE DATABASE sales_forecast_db;
```

The API creates the `users` and `forecast_history` tables automatically when it
starts.

### 4. Configure environment variables

Set `DATABASE_URL` and `SECRET_KEY` in the process environment or in a local
`.env` file. PowerShell examples are provided below.

## Environment variables

| Variable | Required | Default | Description |
|---|---:|---|---|
| `DATABASE_URL` | Yes for non-default database | PostgreSQL URL at `localhost:5432/sales_forecast_db` | SQLAlchemy PostgreSQL connection URL |
| `SECRET_KEY` | Yes for production | Development placeholder | Secret used to sign and verify JWT access tokens |
| `OPTUNA_TRIALS` | No | `30` | Optuna trials used when training each model |

PowerShell example:

```powershell
$env:DATABASE_URL = "postgresql://postgres:YOUR_PASSWORD@localhost:5432/sales_forecast_db"
$env:SECRET_KEY = "replace-this-with-a-long-random-secret"
```

Generate a secret with Python:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Never use the development placeholder or a database password as the production
JWT secret.

## Running the application

Start FastAPI from the repository root:

```powershell
.\venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

Open:

- Web application: <http://127.0.0.1:8000/>
- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>
- Health check: <http://127.0.0.1:8000/health>
- Prometheus metrics: <http://127.0.0.1:8000/metrics>

Models are loaded lazily when the first forecast or model-comparison request is
made. The metrics file is also loaded lazily on the first metrics request.

## API reference

All endpoints except `/health`, `/docs`, `/redoc`, `/metrics`, static frontend
routes, and signup/login require a JWT bearer token.

### Authentication

#### `POST /signup`

Creates a user account.

```json
{
  "email": "user@example.com",
  "password": "at-least-6-characters"
}
```

#### `POST /login`

Returns a bearer token.

```json
{
  "email": "user@example.com",
  "password": "at-least-6-characters"
}
```

Example response:

```json
{
  "access_token": "<jwt>",
  "token_type": "bearer"
}
```

Send authenticated requests as:

```text
Authorization: Bearer <jwt>
```

Tokens expire after 60 minutes.

### Forecasting

#### `POST /forecast`

Returns the inverse-RMSPE ensemble prediction.

```json
{
  "Store": 1,
  "Date": "2015-07-31",
  "DayOfWeek": 5,
  "Promo": 1,
  "StateHoliday": 0,
  "SchoolHoliday": 1,
  "StoreType": 3,
  "Assortment": 1,
  "CompetitionDistance": 1270,
  "CompetitionOpenSinceMonth": 9,
  "CompetitionOpenSinceYear": 2008,
  "Promo2": 0,
  "Promo2SinceWeek": 0,
  "Promo2SinceYear": 0,
  "Year": 2015,
  "Month": 7,
  "Day": 31,
  "WeekOfYear": 31
}
```

Response:

```json
{
  "predicted_sales": 6063.25
}
```

The frontend normally obtains store metadata and calendar values automatically.
API clients must provide the complete request fields shown above.

#### `POST /models/compare`

Returns predictions from XGBoost, LightGBM, CatBoost, Random Forest, and the
ensemble using the same request schema as `/forecast`.

```json
{
  "predictions": {
    "xgboost": 6000.12,
    "lightgbm": 5989.34,
    "catboost": 6041.20,
    "random_forest": 6098.65,
    "ensemble": 6032.18
  }
}
```

### Metadata and results

| Method | Path | Authentication | Purpose |
|---|---|---|---|
| `GET` | `/health` | No | API health status |
| `GET` | `/meta/date-range` | Yes | First and last dates available for lag features |
| `GET` | `/stores/{store_id}` | Yes | Store metadata for one store |
| `GET` | `/models/metrics` | Yes | Validation metrics for every model |
| `GET` | `/history` | Yes | Current user's forecast history |
| `GET` | `/metrics` | No | Prometheus exposition format |

### Forecast history

The `/forecast` endpoint saves an ensemble record. `/models/compare` saves a
record for every returned model. `/history` returns records in descending
request time order:

```json
[
  {
    "store": 1,
    "model_used": "ensemble",
    "predicted_sales": 6032.18,
    "requested_at": "2026-01-01T12:30:00"
  }
]
```

## Training and regenerating models

The shared training process:

1. Reads `Data/processed/train_merged_clean.csv`
2. Builds leakage-safe features
3. Creates a chronological split with the final six weeks for validation
4. Tunes hyperparameters on chronological folds
5. Fits the selected model
6. Saves the model and metrics to `ml/artifacts/`

Train individual models:

```powershell
$env:OPTUNA_TRIALS = "30"
.\venv\Scripts\python.exe -m ml.models.train_xgboost
.\venv\Scripts\python.exe -m ml.models.train_lightgbm
.\venv\Scripts\python.exe -m ml.models.train_catboost
.\venv\Scripts\python.exe -m ml.models.train_random_forest
```

Build the inverse-RMSPE ensemble after training all four models:

```powershell
.\venv\Scripts\python.exe -m ml.models.train_ensemble
```

Regenerate the metrics JSON and console comparison:

```powershell
.\venv\Scripts\python.exe -m ml.save_metrics
```

Training scripts use a fixed random seed of 42 and the first 120,000 training
rows as the tuning window when more data is available.

## Prometheus and Grafana

Start the monitoring services:

```powershell
docker compose up -d
```

- Prometheus: <http://127.0.0.1:9090>
- Grafana: <http://127.0.0.1:3000>
- Grafana initial password: `admin`

Prometheus scrapes `host.docker.internal:8000/metrics` every five seconds.
The FastAPI server must be running outside the monitoring containers.

Useful Grafana setup:

1. Open Grafana and sign in.
2. Add a Prometheus data source with URL `http://prometheus:9090`.
3. Create dashboards using metrics emitted by the FastAPI instrumentator.

Stop monitoring containers:

```powershell
docker compose down
```

## Docker

Build and run only the API container:

```powershell
docker build -t sales-forecast-api .
docker run --rm -p 8000:8000 `
  -e DATABASE_URL="postgresql://postgres:YOUR_PASSWORD@HOST:5432/sales_forecast_db" `
  -e SECRET_KEY="replace-this-with-a-long-random-secret" `
  sales-forecast-api
```

When PostgreSQL or the API container runs in Docker, use a valid Docker network
hostname instead of `localhost`. `localhost` inside the API container refers to
the container itself.

The included `docker-compose.yml` starts only Prometheus and Grafana. It does not
start PostgreSQL or the FastAPI application.

## Project structure

```text
sales-forecast/
├── api/
│   ├── auth/
│   │   ├── jwt_handler.py       # Password hashing and JWT handling
│   │   ├── models.py            # Auth Pydantic models
│   │   └── routes.py            # Signup and login
│   ├── db/
│   │   ├── database.py          # SQLAlchemy engine and session
│   │   └── models.py            # User and forecast history tables
│   ├── forecast/
│   │   ├── routes.py            # Metadata, prediction, metrics, history
│   │   └── schemas.py           # Forecast request and response models
│   └── main.py                  # FastAPI app and static frontend mount
├── frontend/
│   ├── css/style.css
│   ├── js/api.js
│   ├── js/app.js
│   └── index.html
├── ml/
│   ├── artifacts/               # Saved models and metrics
│   ├── models/                 # Individual training scripts
│   ├── evaluate.py             # Split and metrics utilities
│   ├── features.py             # Shared feature engineering
│   └── save_metrics.py         # Metric JSON generator
├── Data/
│   ├── processed/
│   └── raw/
├── monitoring/
│   └── prometheus.yml
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Troubleshooting

### PostgreSQL connection fails

- Confirm PostgreSQL is running.
- Confirm `sales_forecast_db` exists.
- URL-encode special characters in the database password.
- Set `DATABASE_URL` to a valid SQLAlchemy PostgreSQL URL.

### No historical data for a store/date

The processed CSV must contain rows for the selected store earlier than the
selected date. The frontend restricts dates to the dataset range, but historical
availability may still vary by store.

### Model artifact is missing

Run the four individual training commands and then `ml.models.train_ensemble`.
The API expects every artifact under `ml/artifacts/`.

### Invalid or expired token

Log in again to obtain a new bearer token. Access tokens expire after 60 minutes.

### Metrics page or Chart.js unavailable

Confirm the application can reach `cdn.jsdelivr.net` for the Chart.js browser
bundle and `fonts.googleapis.com` for the optional Inter font.

### Port already in use

Use an alternate Uvicorn port:

```powershell
.\venv\Scripts\python.exe -m uvicorn api.main:app --reload --port 8001
```
