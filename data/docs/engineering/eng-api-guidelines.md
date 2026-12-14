# API Design Guidelines

Conventions for public and internal HTTP APIs.

## Versioning

Put the major version in the path, for example /v2/invoices. Deprecated versions are supported for 12 months.

## Errors

Return errors as JSON with a code, a message and a request id. The code TG-429 means the client exceeded its rate limit.

## Rate limits

The default rate limit is 600 requests per minute per API key.
