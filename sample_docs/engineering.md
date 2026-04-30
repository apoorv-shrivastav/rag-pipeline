# Acme Engineering Handbook (excerpt)

## Stack

The Acme Cloud control plane is written primarily in Go and Python. The web
console is a TypeScript SPA. Hardware firmware is C and Rust.

## Release cadence

Acme Cloud ships continuously. Firmware ships on a quarterly train with
critical fixes patched out-of-band.

## Incident response

Severity levels:

- **SEV-1** — broad customer-facing outage. Page on-call immediately.
- **SEV-2** — degraded service for a subset of customers.
- **SEV-3** — internal-only impact.

All SEV-1 and SEV-2 incidents require a written postmortem within five
business days. Postmortems are blameless and focus on systemic causes.

## On-call

Engineers carry the pager on a one-week rotation. Rotation handoffs happen
Tuesdays at 10:00 PT.
