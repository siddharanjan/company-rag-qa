# Platform Architecture Overview

The main services that make up the Tallgrass platform.

## Services

| Service | Language | Datastore | Owner team |
| --- | --- | --- | --- |
| gateway | Go | Redis | Platform |
| billing | Java | PostgreSQL | Payments |
| ingest | Python | Kafka | Data |
| reports | Python | ClickHouse | Data |

## Regions

The platform runs in Frankfurt and Ohio. Customer data stays in the region chosen at signup.
