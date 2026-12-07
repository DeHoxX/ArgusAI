# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.3.x` (local-only Phase 2.5/3) | Active security fixes |
| `< 0.3.0` | Unsupported (upgrade to `0.3.x`) |

## Reporting a Vulnerability

**Please do not open public GitHub issues with working exploits, credentials, or sensitive camera footage.**

1. Use **GitHub Private Vulnerability Reporting** (`Security -> Advisories -> Report a vulnerability`) on the repository, or contact maintainers requesting a private channel before sharing reproduction payloads.
2. Include:
   - Affected file/endpoint/CLI command and version (`v0.3.0` or commit SHA)
   - Steps to reproduce safely on localhost/synthetic fixtures
   - Impact assessment (auth bypass, path traversal, YAML deserialization/DoS, prompt injection, credential leak, etc.)
3. **Coordinated Disclosure**: Maintainers aim to acknowledge reports within 72 hours and provide a patched release or mitigation advisory under a coordinated 90-day disclosure window unless active exploitation requires immediate notice.

## Threat Model & Baseline Controls

- **Local Password Auth**: Argon2id password hashes (`argon2-cffi`), non-empty interactive admin setup (`scripts/init_admin.py` / one-time `/api/v1/auth/bootstrap-admin`), brute-force rate limiting (`429`), short-lived access JWTs, and rotating refresh tokens.
- **Feed Secret Protection**: RTSP/source credentials are encrypted at rest via AES-256-GCM and redacted from `/api/v1/feeds` and logs.
- **Untrusted YAML & Prompt Isolation**: Community YAMLs are pre-checked for size (`<= 128 KB`), UTF-8, anchor/alias bombs, custom YAML tags, secret leaks, JSON Schema conformance, protected-trait inference, and SPDX compliance before load.
- **Zero Secrets & Zero Docker in CI**: Workflows run strictly with `permissions: contents: read`, SHA-pinned actions, no `pull_request_target`, and automated secret regex scans (`scripts/audit_licenses_and_sbom.py --check`).
