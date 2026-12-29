# Security Policy

## Reporting a Vulnerability

Please **do not** open a public issue for security vulnerabilities, exposed credentials, or privacy concerns. Contact the repository maintainer privately via GitHub Security Advisories or directly through the repository owner profile (**[@NagulSyed123](https://github.com/NagulSyed123)**).

## Security Controls

- **Zero committed secrets:** Credentials are supplied via `.env` (git-ignored; `chmod 600 .env`) or runtime environment variables.
- **Strict HTTP security headers:** Nonce-based Content-Security-Policy (`style-src 'self'`, zero external CDNs), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Permissions-Policy: camera=(), geolocation=(), microphone=(self)`, and conditional HTTPS HSTS.
- **Fail-closed admin guard:** When `AIRSEVA_ENV=production`, mutating `POST` endpoints (`/api/scheduler/*`, `/api/monitoring/reconcile`) require `X-Admin-Token` matching `AIRSEVA_ADMIN_TOKEN`.
- **Allowlisted downloads & CSV safety:** Report downloads validate against a strict server-side allowlist; CSV exports neutralize spreadsheet formula prefixes.
- **Stateless health inputs:** Personal health profiles and condition selections are processed in-memory without server-side persistence.
- **Automated scanning:** GitHub Actions runs static CSP/secret checks and `pip-audit` on every push and pull request.
- **Trusted proxy handling:** Rate-limit client IP extraction ignores `X-Forwarded-For` by default and uses `remote_addr`. Proxy headers are honored only when `AIRSEVA_TRUST_PROXY=1` and the immediate peer matches `AIRSEVA_TRUSTED_PROXIES` (default loopback `127.0.0.1,::1`), walking rightward by `AIRSEVA_TRUSTED_PROXY_HOPS` (default `1`).

## Known Upstream Dependency Advisories

- **`pillow 13.0.0` — `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`):** Transitive dependency (`matplotlib` → `catboost`). Affects `ImageMath` integer division/modulo (`INT32_MIN / -1`) on crafted mode-`I` TIFF inputs (DoS).
  - **Upstream status (verified 2026-12-29 against PyPI):** `13.0.0` is the latest published Pillow release; patched `>= 13.1.0` is not yet released on PyPI.
  - **Applicability & mitigation:** AirSeva's production web runtime (`app.py`, `src/`) never imports `PIL` or `ImageMath` and never processes user-supplied TIFF images. Only offline rendering scripts under `docs/animation_src/` import `PIL.Image`, `ImageDraw`, `ImageFilter`, and `ImageFont`.
  - **Residual risk:** Negligible in the AirSeva runtime. Re-check on next release and remove `--ignore-vuln CVE-2026-137940` from `.github/workflows/ci.yml` once a patched Pillow wheel is published.
