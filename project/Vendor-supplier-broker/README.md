---
title: Vendor-supplier-broker
app_file: app.py
sdk: gradio
sdk_version: 5.49.1
---

# S2P Broker To-Do Generator

This Space demonstrates a broker that translates vendor and supplier communications into structured data and actionable to-do lists.

## What it does

- Accepts either JSON input or plain email text.
- Uses an LLM to detect the S2P event type.
- Extracts structured data from unstructured emails.
- Generates to-do items and shows live updates as tasks complete.
- Produces an email-friendly summary.
- Sends a single Pushover notification for meaningful events.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

## Space secrets

Set these in the Space Settings -> Secrets:

- OPENAI_API_KEY (required)
- PUSHOVER_APP_TOKEN (optional)
- PUSHOVER_USER_KEY (optional)

## Input examples

### JSON

```json
{
  "reference": "PO-77012",
  "items": [{ "sku": "DOCK-11", "qty": 25, "price": 89.0 }],
  "requester": "IT",
  "total": 2225.0
}
```

### Email

```
Subject: Order for safety gloves
Hi, please ship 50 safety gloves (SKU GLV-200) at $4.50 each to our warehouse by next Friday.
PO reference: PO-77012. Total expected: $225. Requester: Facilities team.
Thanks,
Vendor Ops
```

## Notes

Meaningful events that trigger Pushover notifications:

- PO_SENT
- PO_ACK_RECEIVED
- ASN_RECEIVED
- INVOICE_RECEIVED
- PAYMENT_SENT
