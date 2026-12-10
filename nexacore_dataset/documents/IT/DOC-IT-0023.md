---
document_id: DOC-IT-0023
title: "PostgreSQL Incident Report IT-INC-0042"
department: IT
document_type: incident_report
project_id: PRJ-2025-021
client_id: CLI-004
author: "Anas Fassi"
created_at: 2024-02-29
updated_at: 2024-03-11
confidentiality: confidential
tags: ["it", "incident_report", "IT-INC-0042", "PRJ-2025-021", "postgresql"]
related_documents: ["DOC-OPE-0120", "DOC-IT-0028", "DOC-IT-0034"]
---

# PostgreSQL Incident Report IT-INC-0042

On 29 February 2024, IT-INC-0042 recorded elevated PostgreSQL connection failures affecting the MediLink Patient Portal (PRJ-2025-021). The event began at 09:18 Casablanca time after a scheduled reporting job opened connections faster than the application pool could release them. API requests returned intermittent 503 responses for 22 minutes. No patient records were lost or exposed.

## Diagnosis and response
The on-call engineer confirmed database health but found the application connection pool at its configured limit. The reporting worker had been deployed without a concurrency cap. IT temporarily reduced worker concurrency, drained idle connections, and restored API health at 09:40. Engineering then added a bounded worker queue and a connection-pool saturation alert.

The incident severity was SEV-2 because a client-facing service was degraded but recovered without data loss. Mehdi Alaoui (EMP-004) coordinated IT response; Hanae Idrissi (EMP-009) owned the application fix. The service owner verified successful API and database checks before closure.

Corrective actions were to cap reporting concurrency, alert at 70% pool utilization, and load-test batch traffic before the next release. The incident record references the PostgreSQL data model in DOC-ENG-0046 and follows the incident management procedure in DOC-OPE-0116. IT closed IT-INC-0042 after the alert and load test passed on 11 March 2024.
