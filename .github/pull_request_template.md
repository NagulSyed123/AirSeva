## Summary

Briefly describe what this PR changes and why.

## Checklist

- [ ] No secrets, `.env` files, databases, raw datasets, or local machine paths added
- [ ] Frozen runtime model binaries and `MODEL_CHECKSUMS.json` preserved unchanged
- [ ] Zero inline `style=""`, `.style.*`, or `.innerHTML` introduced (strict CSP)
- [ ] `python -m compileall -q app.py config.py src scripts tests` and `node --check static/js/*.js` pass
- [ ] CI-compatible `pytest` suite passes locally
