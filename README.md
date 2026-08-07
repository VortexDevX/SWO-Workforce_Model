# Workforce ML

Scheduled analytics worker for Employee Management. It reads feature data through Employee API, trains three model families, stores replaceable local artifacts, and posts current predictions back through the API.

## Models

- Productivity — XGBoost regression.
- Workload — per-employee Prophet models with implemented fallback behavior.
- Burnout — XGBoost classification and risk scoring.

No component connects directly to PostgreSQL. `ML_API_KEY` authenticates it to API endpoints and must match Employee API `ML_MODEL_API_KEY`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
python preflight.py
```

`ALLOW_SYNTHETIC_DATA=false` is the safe production default. Turn it on only for an explicit local experiment; production should fail visibly when real data is unavailable.

## Commands

```powershell
python pipeline.py train
python pipeline.py predict
python pipeline.py full
python scheduler.py
```

`scheduler.py` is a development/standalone option. Production Ubuntu uses systemd one-shot services and timers instead.

## Production schedule

The verified production path is `/opt/Employee-Management/workforce-ml`; the environment file is `.env` and the virtual environment is `venv`.

- `workforce-ml-predict.timer`: daily at 02:00, persistent, up to five minutes randomized delay.
- `workforce-ml-train.timer`: Sunday at 01:00, persistent, up to five minutes randomized delay.

The services become inactive after a successful one-shot run. Check `Result`, `ExecMainStatus`, and logs rather than expecting them to remain active.

## Verification

```powershell
python -m pytest -q
python -m ruff check .
python -m compileall -q .
python preflight.py
```

`preflight.py` requires the real configured API and key; unit tests do not.

Read [Workforce ML guide](../docs/WORKFORCE_ML.md) for model/data flow, artifacts, retry behavior, timers, and failure handling. Cross-service documentation starts at [../docs/README.md](../docs/README.md).
