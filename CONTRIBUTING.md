# Contributing to AirSeva

Thank you for your interest in contributing to **AirSeva V3.12**.

## Development Setup

1. Follow Section 9 of [README.md](README.md) to install Python `3.11` dependencies and restore the `v3.12.0-models` artifacts.
2. Install test and audit tools:
   ```bash
   pip install -r requirements-dev.txt pip-audit
   ```
3. Run verification before opening a pull request:
   ```bash
   python scripts/verify_models.py
   python -m compileall -q app.py config.py src scripts tests
   for f in static/js/*.js; do node --check "$f"; done
   pytest tests -v --ignore=tests/test_airseva.py \
     -k "not test_playback_dates_and_frame_no_interpolation and not test_stations_endpoint_readonly_and_resolution_honesty"
   ```

## Project Guardrails

- **Frozen ML artifacts:** Do not modify, retrain, or overwrite any of the 8 runtime `.joblib` bundles without a versioned release, updated `MODEL_CHECKSUMS.json`, and explicit maintainer approval.
- **No secrets or datasets in Git:** Never commit `.env` files, API tokens, SQLite databases, raw third-party datasets, or local filesystem paths.
- **Strict CSP & security:** Avoid inline `style=""` attributes, `.style.*`, and `.innerHTML` in frontend code; preserve CSRF and admin-token checks on mutating `POST` routes.
- **Scientific transparency:** Never fabricate observations, substitute historical replay silently for live telemetry, or mix horizon windows in comparisons.
