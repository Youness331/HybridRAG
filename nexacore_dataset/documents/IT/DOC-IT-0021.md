---
document_id: DOC-IT-0021
title: "AWS Access Management Policy"
department: IT
document_type: policy
project_id: null
client_id: null
author: "Mehdi Alaoui"
created_at: 2024-02-07
updated_at: 2024-02-18
confidentiality: internal
tags: ["it", "policy", "aws-iam", "identity-access", "governance"]
related_documents: ["DOC-ENG-0058", "DOC-IT-0026", "DOC-IT-0032"]
---

# AWS Access Management Policy

This organization-wide policy governs human and service access to NexaCore AWS accounts. AWS IAM roles are the standard mechanism for granting permissions; shared user credentials and long-lived access keys are prohibited except for a documented, time-limited technical exception.

## Request and approval
An access request identifies the employee, AWS account, requested IAM role, business purpose, required duration, and any client or production-data scope. The employee's manager and the service owner approve the request before IT provisions access. Production write access requires a separate justification and explicit service-owner approval. Requests and approvals are retained in the IT service ticket.

## Access controls and review
All console users authenticate with multi-factor authentication through the approved identity service. Roles follow least privilege and are scoped to the minimum accounts and actions necessary. Elevated access is time-bound to 90 days or less and must be renewed with fresh approval. The IT Operations team reviews privileged role assignments quarterly with service owners and removes access when an employee changes role or leaves NexaCore.

Break-glass access is limited to named IT responders, triggers an alert, and must be reviewed on the next business day. Secrets belong in the approved secrets manager, never in source control, chat, or local configuration files. Suspected credential exposure is reported immediately under the incident process.

Mehdi Alaoui (EMP-004), IT Operations Manager, owns this policy. An exception requires a ticket, risk rationale, compensating controls, approver, expiry date, and follow-up owner. Related controls include the identity review in DOC-IT-0026 and endpoint standard DOC-IT-0032.
