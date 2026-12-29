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
