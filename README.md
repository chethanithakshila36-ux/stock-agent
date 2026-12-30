# Property-Aware Intelligent Agent for Stock Direction Prediction

Leakage-safe study on the Colombo Stock Exchange using closing prices only.
Research prototype. Not financial advice.

## Folders
- src/data, src/diagnostics, src/evaluation: Member A
- src/models, src/agent, src/explain, app: Member B

## Setup (Python 3.11)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## Data
Source: Yahoo Finance. Run: python -m src.data.download JKH, then python -m src.data.clean JKH
