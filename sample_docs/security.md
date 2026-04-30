# Acme Security & Compliance

## Authentication

Acme supports **single sign-on** via SAML 2.0 and OpenID Connect (OIDC) on
all paid plans. Local username/password authentication remains available
for trial and Maker-tier accounts.

Multi-factor authentication is supported via TOTP and WebAuthn, and is
mandatory for all administrator accounts on the Studio and Enterprise plans.

## Data handling

Customer data is encrypted at rest using AES-256 and in transit using
TLS 1.2 or higher. Backups are encrypted with the same standards and
retained for 90 days.

## Data deletion

Customers can request deletion of their data at any time. Acme processes
data deletion requests **within 30 days** of receipt and confirms in
writing once deletion is complete. Backups are purged on the next 90-day
rotation.

## Compliance

Acme is SOC 2 Type II audited annually. The most recent report is
available under NDA from the trust portal. We are not currently HIPAA
covered; do not store protected health information in Acme products.

## Reporting vulnerabilities

Email security@acme.example. Acme runs a private bug-bounty program and
will respond to validated reports within five business days.
