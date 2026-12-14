# Incident Response Runbook

How engineering handles production incidents.

## Severity levels

| Severity | Definition | Response time | Status updates |
| --- | --- | --- | --- |
| SEV1 | Full outage or data loss | 15 minutes | Every 30 minutes |
| SEV2 | Major feature broken | 30 minutes | Every 2 hours |
| SEV3 | Minor degradation | Next business day | Daily |

## Roles

The first responder is incident commander until someone else accepts the role. The commander coordinates and does not debug.

## Postmortems

A blameless postmortem is due within 5 business days for every SEV1 and SEV2.
