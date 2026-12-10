---
document_id: DOC-ENG-0054
title: "Release Checklist"
department: Engineering
document_type: procedure
project_id: null
client_id: null
author: "Samir Tazi"
created_at: 2024-07-16
updated_at: 2024-07-27
confidentiality: internal
tags: ["engineering", "procedure", "release", "deployment", "quality"]
related_documents: ["DOC-OPE-0124", "DOC-ENG-0060", "DOC-FIN-0065"]
---

# Release Checklist

This checklist is required for every production release. The release owner records the service, version, change ticket, deployment window, and rollback owner before requesting approval.

## Before deployment
- Confirm peer review is complete and the CI unit and integration test suites pass.
- Check that the security scan has no unresolved critical or high-severity finding, or attach an approved exception.
- Review database migrations for compatibility, backup requirements, and a tested rollback path.
- Verify configuration and secrets are read from approved stores; do not include credentials in the release package.
- Deploy to staging and record smoke-test results and service-owner acceptance.
- Obtain change approval and notify the Operations release coordinator of the deployment window.

## Release and verification
The release owner monitors health checks, error rates, and key user journeys during rollout. If a health check fails or an agreed service threshold is breached, pause the rollout and execute the documented rollback. Record start and completion times, deployed version, validation results, incidents, and any follow-up actions in the change ticket.

Samir Tazi (EMP-008), Principal Cloud Engineer, maintains this procedure. The deployment runbook is DOC-ENG-0045; operational handoff and service escalation follow the release coordination process in DOC-OPE-0126.
