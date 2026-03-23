

# Final README + Ubuntu Server Deployment

## `README.md`

```markdown
# Workforce ML — Smart Workforce Optimization

Standalone ML service that trains predictive models on employee data and writes
predictions back to the Employee API database.

## Models

| Model | Algorithm | Target | Primary Metric |
|-------|-----------|--------|----------------|
| **Productivity** | XGBoost Regression | Score 0–100 + trend | R² |
| **Workload** | Prophet (per-employee) + XGBoost fallback | Next-week hours + status | MAE |
| **Burnout** | XGBoost Classification | Risk level (low/medium/high) | F1 macro |

## Architecture

```
┌─────────────────┐     GET /api/v1/ml/features      ┌──────────────┐
│                 │ ◄──────────────────────────────── │              │
│   ML Pipeline   │                                   │ Employee API │
│                 │ ──────────────────────────────── ► │              │
│  (this module)  │    POST /api/v1/ml/predictions    │  (FastAPI)   │
└─────────────────┘                                   └──────┬───────┘
                                                             │
                                                      ┌──────▼───────┐
                                                      │  PostgreSQL  │
                                                      │ employee_db  │
                                                      └──────────────┘
```

## Project Structure

```
workforce-ml/
├── config.py                  # Central configuration
├── api_client.py              # REST client with retry + upsert handling
├── data_preprocessing.py      # Shared feature engineering
├── pipeline.py                # Train/predict orchestrator
├── scheduler.py               # Daily/weekly schedule runner
├── generate_synthetic_data.py # Synthetic data generator (development)
├── discover_employees.py      # Probe valid employee IDs
├── diagnose_api.py            # API connectivity diagnostic
├── preflight.py               # Quick connectivity check
├── models/
│   ├── __init__.py
│   ├── productivity_model.py  # XGBoost regression + trend
│   ├── workload_model.py      # Prophet + XGBoost fallback
│   └── burnout_model.py       # XGBoost binary/multiclass
├── saved_models/              # Trained model artifacts (auto-created)
├── logs/                      # Pipeline logs (auto-created)
├── .env                       # API credentials (not in git)
├── requirements.txt
└── Dockerfile
```

## Prerequisites

- Python 3.10+
- Access to the Employee API (`GET /api/v1/ml/features`, `POST /api/v1/ml/predictions`)
- API key with `ml_model` role
- `daily_employee_metrics` table populated in the database

## Setup

### Local Development (Windows/Mac)

```bash
cd workforce-ml
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
.venv\Scripts\activate           # Windows

pip install -r requirements.txt

cp .env.example .env
# Edit .env with your API key
```

### Server Deployment (Ubuntu)

```bash
cd /opt
sudo git clone <repo-url> workforce-ml    # or copy files
cd /opt/workforce-ml

sudo python3 -m venv venv
sudo /opt/workforce-ml/venv/bin/pip install -r requirements.txt

sudo cp .env.example .env
sudo nano .env    # Set ML_API_KEY
```

## Configuration

All settings are in `.env`:

```env
API_BASE_URL=https://manan.digimeck.in
ML_API_KEY=your_64_char_api_key_here
SCHEDULE_TIME=02:00
TRAINING_DATA_LIMIT=10000
MIN_HISTORY_DAYS=30
```

## Usage

### Commands

```bash
# Train all models + run predictions
python pipeline.py full

# Train models only
python pipeline.py train

# Run predictions only (requires trained models)
python pipeline.py predict

# Start scheduler (daily predict at 2 AM, weekly retrain Sundays)
python scheduler.py
```

### Diagnostics

```bash
# Quick API connectivity check
python preflight.py

# Deep API diagnostic
python diagnose_api.py

# Find valid employee IDs in database
python discover_employees.py

# Generate synthetic data for testing
python generate_synthetic_data.py --days 90
```

## Prediction Output

Each run saves 3 predictions per employee:

| Type | Fields Saved |
|------|-------------|
| `productivity` | `score` (0-100), `future_productivity_trend` (Increasing/Stable/Decreasing) |
| `workload` | `score` (intensity 0-150), `predicted_workload_hours`, `future_workload_status` (Overloaded/Normal/Underloaded) |
| `burnout` | `score` (P(high) × 100), `risk_level` (low/medium/high) |

## Scheduling

### Option A: systemd timer (recommended for servers)

```bash
sudo systemctl enable workforce-ml-predict.timer
sudo systemctl start workforce-ml-predict.timer
```

### Option B: cron

```bash
# Daily predictions at 2 AM
0 2 * * * cd /opt/workforce-ml && /opt/workforce-ml/venv/bin/python pipeline.py predict

# Weekly retrain on Sundays at 1 AM
0 1 * * 0 cd /opt/workforce-ml && /opt/workforce-ml/venv/bin/python pipeline.py train
```

### Option C: Python scheduler

```bash
python scheduler.py    # Blocks, runs forever
```

## Model Artifacts

Saved under `saved_models/`:

| File | Model |
|------|-------|
| `productivity_model.pkl` | XGBoost regressor + feature list + metrics |
| `burnout_model.pkl` | XGBoost classifier + label mappings + metrics |
| `workload_fallback.pkl` | XGBoost fallback for employees with < 30 days |
| `workload_prophet/emp_N.pkl` | Per-employee Prophet models |

## API Endpoints Used

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/api/v1/ml/features?limit=N` | Fetch training data from `ml_feature_view` |
| `GET` | `/api/v1/ml/features/{id}?days=N` | Fetch single employee features |
| `POST` | `/api/v1/ml/predictions` | Save/update a prediction (upsert) |
| `POST` | `/api/v1/ml/predictions/batch` | Save multiple predictions |
| `GET` | `/api/v1/ml/predictions/{id}` | Read predictions for an employee |
| `GET` | `/api/v1/ml/predictions/latest/{id}` | Latest prediction per type |

## Idempotency

The API uses upsert logic: re-running predictions for the same date updates
existing rows instead of creating duplicates. Safe to run multiple times.

## Logs

Pipeline logs are written to `logs/pipeline_YYYYMMDD_HHMM.log`.
```

---

## Server Deployment — Complete Step-by-Step

### Step 1: Copy Files to Server

From your **Windows machine**:

```powershell
# Option A: scp the entire folder
scp -r "C:\Users\manan\OneDrive\Documents\Projects\Employee management\Model & Frontend\workforce-ml" ubuntu@your-server-ip:/tmp/workforce-ml

# Option B: if using git, push and clone on server
```

On the **Ubuntu server**:

```bash
# Move to /opt
sudo mv /tmp/workforce-ml /opt/workforce-ml
sudo chown -R ubuntu:ubuntu /opt/workforce-ml
cd /opt/workforce-ml
```

### Step 2: Create Virtual Environment + Install Dependencies

```bash
cd /opt/workforce-ml
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Configure Environment

```bash
cp .env.example .env
nano .env
```

Set these values:

```env
API_BASE_URL=https://manan.digimeck.in
ML_API_KEY=cc2847f4xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx36c1
SCHEDULE_TIME=02:00
TRAINING_DATA_LIMIT=10000
MIN_HISTORY_DAYS=30
```

### Step 4: Test It Works

```bash
cd /opt/workforce-ml
source venv/bin/activate

# Quick connectivity check
python preflight.py

# Full train + predict
python pipeline.py full
```

**Expected:**

```
Fetched 540 rows for 6 employees
Training: productivity — R² 0.698
Training: workload — prophet=6
Training: burnout — F1 0.824
Predicting: productivity — 6/6
Predicting: workload — 6/6
Predicting: burnout — 6/6
```

### Step 5: Set Up Automatic Scheduling with systemd

Create **three files** on the server:

#### 5a. Prediction service (runs the predict command)

```bash
sudo nano /etc/systemd/system/workforce-ml-predict.service
```

```ini
[Unit]
Description=Workforce ML — Daily Predictions
After=network.target employee-api.service
Wants=employee-api.service

[Service]
Type=oneshot
User=ubuntu
Group=ubuntu
WorkingDirectory=/opt/workforce-ml
Environment=PATH=/opt/workforce-ml/venv/bin:/usr/bin
ExecStart=/opt/workforce-ml/venv/bin/python pipeline.py predict
StandardOutput=append:/opt/workforce-ml/logs/predict.log
StandardError=append:/opt/workforce-ml/logs/predict.log
TimeoutStartSec=300

[Install]
WantedBy=multi-user.target
```

#### 5b. Prediction timer (fires daily at 2 AM)

```bash
sudo nano /etc/systemd/system/workforce-ml-predict.timer
```

```ini
[Unit]
Description=Workforce ML — Daily Prediction Timer

[Timer]
OnCalendar=*-*-* 02:00:00
Persistent=true
RandomizedDelaySec=300

[Install]
WantedBy=timers.target
```

#### 5c. Weekly retrain service

```bash
sudo nano /etc/systemd/system/workforce-ml-train.service
```

```ini
[Unit]
Description=Workforce ML — Weekly Model Retrain
After=network.target employee-api.service
Wants=employee-api.service

[Service]
Type=oneshot
User=ubuntu
Group=ubuntu
WorkingDirectory=/opt/workforce-ml
Environment=PATH=/opt/workforce-ml/venv/bin:/usr/bin
ExecStart=/opt/workforce-ml/venv/bin/python pipeline.py train
StandardOutput=append:/opt/workforce-ml/logs/train.log
StandardError=append:/opt/workforce-ml/logs/train.log
TimeoutStartSec=600

[Install]
WantedBy=multi-user.target
```

#### 5d. Weekly retrain timer (fires every Sunday at 1 AM)

```bash
sudo nano /etc/systemd/system/workforce-ml-train.timer
```

```ini
[Unit]
Description=Workforce ML — Weekly Retrain Timer

[Timer]
OnCalendar=Sun *-*-* 01:00:00
Persistent=true
RandomizedDelaySec=300

[Install]
WantedBy=timers.target
```

### Step 6: Enable and Start the Timers

```bash
# Create log directory
mkdir -p /opt/workforce-ml/logs

# Reload systemd
sudo systemctl daemon-reload

# Enable timers (survive reboots)
sudo systemctl enable workforce-ml-predict.timer
sudo systemctl enable workforce-ml-train.timer

# Start timers now
sudo systemctl start workforce-ml-predict.timer
sudo systemctl start workforce-ml-train.timer

# Verify timers are active
sudo systemctl list-timers | grep workforce
```

**Expected output:**

```
NEXT                         LEFT          LAST   PASSED   UNIT                          ACTIVATES
Wed 2026-03-19 02:00:00 UTC  5h left       n/a    n/a      workforce-ml-predict.timer    workforce-ml-predict.service
Sun 2026-03-22 01:00:00 UTC  3 days left   n/a    n/a      workforce-ml-train.timer      workforce-ml-train.service
```

### Step 7: Test the Services Manually

```bash
# Run prediction service manually (doesn't wait for timer)
sudo systemctl start workforce-ml-predict.service

# Check if it succeeded
sudo systemctl status workforce-ml-predict.service

# Check the log
tail -20 /opt/workforce-ml/logs/predict.log

# Run training service manually
sudo systemctl start workforce-ml-train.service
sudo systemctl status workforce-ml-train.service
tail -20 /opt/workforce-ml/logs/train.log
```

### Step 8: Verify Everything

```bash
# Check timers
sudo systemctl list-timers | grep workforce

# Check service status
sudo systemctl status workforce-ml-predict.service
sudo systemctl status workforce-ml-train.service

# Check logs
tail -50 /opt/workforce-ml/logs/predict.log
tail -50 /opt/workforce-ml/logs/train.log

# Check database for today's predictions
sudo -u postgres psql -d employee_db -c "
SELECT employee_id, prediction_type, score, risk_level,
       future_productivity_trend, future_workload_status,
       prediction_date
FROM ml_predictions
WHERE prediction_date = CURRENT_DATE
ORDER BY employee_id, prediction_type;
"
```

---

## Quick Reference Card

```
┌────────────────────────────────────────────────────────────────┐
│                    WORKFORCE ML — COMMANDS                     │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│  MANUAL                                                        │
│    cd /opt/workforce-ml && source venv/bin/activate             │
│    python pipeline.py full      # train + predict              │
│    python pipeline.py train     # retrain models               │
│    python pipeline.py predict   # run predictions              │
│                                                                │
│  SCHEDULED (automatic)                                         │
│    Daily 2 AM  → workforce-ml-predict.timer                    │
│    Sunday 1 AM → workforce-ml-train.timer                      │
│                                                                │
│  MONITORING                                                    │
│    sudo systemctl list-timers | grep workforce                 │
│    sudo systemctl status workforce-ml-predict                  │
│    tail -f /opt/workforce-ml/logs/predict.log                  │
│                                                                │
│  TROUBLESHOOTING                                               │
│    python preflight.py          # check API connectivity       │
│    python diagnose_api.py       # deep API diagnostic          │
│    sudo journalctl -u workforce-ml-predict -n 50               │
│                                                                │
│  DATABASE CHECK                                                │
│    sudo -u postgres psql -d employee_db                        │
│    SELECT COUNT(*) FROM ml_predictions                         │
│      WHERE prediction_date = CURRENT_DATE;                     │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```