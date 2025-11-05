# Weather Forecasting and Prediction— Hidden Markov Model (HMM)

This repository contains a small project that uses a Gaussian Hidden Markov Model (via `hmmlearn`) to infer hidden hourly weather states from historical hourly weather data for Jaipur.

## What this does
- Loads hourly weather data (CSV), normalizes selected features, trains a Gaussian HMM, and predicts a hidden state for each hour.
- Saves results to `hourly_weather_states_output.csv` and prints the mean feature values per hidden state.
- Produces a simple time-series plot of hidden states.

## Files
- `weather_hmm_hourly.py` — main script that trains the HMM and produces outputs.
- `jaipur_selected.csv`— input data file(s). The script expects a CSV with the following columns (at minimum): `date_time`, `tempC`, `humidity`, `precipMM`, `cloudcover`.
- `hourly_weather_states_output.csv` — generated output (created after running the script).
- `requirements.txt` — pinned dependency versions for reproducing the environment.

## Prerequisites
- Python 3.10+ (this project was prepared using Python 3.12 in a virtual environment).
- A virtual environment is recommended to isolate dependencies.

## Install (PowerShell)
1. From project root, create/activate a virtual environment (if you don't have one):

```powershell
# Create venv (only if you haven't already)
python -m venv .venv

# Upgrade pip inside the venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip

# Install dependencies from requirements.txt
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

2. If you already have the `.venv` created for this project, you can use the full path (example used in this project):

```powershell
& "C:/Users/tanus/OneDrive/Desktop/design project/.venv/Scripts/python.exe" -m pip install -r requirements.txt
```

## Run
From the project root (PowerShell):

```powershell
# Run the script using the venv python
& "C:/Users/tanus/OneDrive/Desktop/design project/.venv/Scripts/python.exe" weather_hmm_hourly.py
```

Expected behavior:
- The script prints the average values per hidden state.
- A plot window will open showing hidden states by time (requires GUI / desktop environment).
- Output CSV `hourly_weather_states_output.csv` will be written to the project root.

## Required CSV columns
The script expects the input CSV to have (at minimum):
- `date_time` — parseable by `pandas.to_datetime`
- `tempC` — numeric temperature values
- `humidity` — numeric humidity
- `precipMM` — numeric precipitation
- `cloudcover` — numeric cloud coverage



