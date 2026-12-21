# Human review, persistence and API

Risky replies are not sent automatically: the graph pauses and waits for a person to
approve, edit or reject the draft. Paused tickets are saved in SQLite (`triage.db`), so they
can be reviewed later, from another process, through the CLI or the HTTP API.
(Built in Week 3.) How pausing works: [architecture.md](architecture.md#pausing-for-a-human-interrupt-checkpointer-and-thread_id).

## When is a ticket risky?
`risk_check` is plain code (no model call); the rules are in one block at the top of
[nodes.py](../src/triage/nodes.py). Any match makes the ticket risky:

| Rule | Reason shown to the reviewer |
|---|---|
| intent is `get_refund` | `refund request` |
| the message contains `lawyer`, `sue`, `court`, `chargeback` or `legal action` (whole words, any case; "issue" does not match "sue") | `legal threat: <word>` |
| the model marked the message as very angry or abusive (`angry`, asked for in the classify call: no extra model call) | `angry or abusive tone` |

Messages routed to `handoff` (off-topic, or asking for a person) skip the risk check: they
already go to a human.

## Final statuses
| Status | Meaning | Reply recorded |
|---|---|---|
| `pending_review` | paused at `human_review`, waiting for a person (not stored; read from the checkpoint) | no (draft only) |
| `sent` | not risky, or approved as drafted | the draft |
| `edited_and_sent` | a reviewer replaced the draft | the new text |
| `rejected` | a reviewer stopped it | none |
| `handed_off` | routed to a human agent | the handoff message |

`finalize` records every finished ticket with the `create_support_record` LangChain tool,
which appends one JSON line to `data/outbox.jsonl` (gitignored): `ticket_id`, `status`,
`category`, `intent`, `risk_reasons`, `reply` and `timestamp`. It stands in for a real
helpdesk API. `ask` and `triage` are throwaway runs with no ticket id: they never write it.

## CLI
```powershell
.venv\Scripts\python -m triage.cli submit "<message>"     # 1-2 model calls; prints id and status
.venv\Scripts\python -m triage.cli pending                # tickets waiting for review
.venv\Scripts\python -m triage.cli status <ticket_id>     # saved state; waiting or not
.venv\Scripts\python -m triage.cli review <ticket_id> --action approve
.venv\Scripts\python -m triage.cli review <ticket_id> --action edit --text "New reply"
.venv\Scripts\python -m triage.cli review <ticket_id> --action reject
```
`review` makes no model calls. Reviewing an unknown id, or a ticket that is not waiting,
prints an error instead.

### Example session
Illustrative output: your ticket id and the model's wording will differ.
```text
> .venv\Scripts\python -m triage.cli submit "I want a refund now or I will call my lawyer"
Ticket:   3f9a1c2e
Category: REFUND
Intent:   get_refund
Risky:    True  refund request, legal threat: lawyer
Status:   pending_review

Draft reply (waiting for review):
I'm sorry for the trouble. To request a refund, ...
ShopNest Support

Next: review 3f9a1c2e --action approve|edit|reject [--text "..."]

> .venv\Scripts\python -m triage.cli pending
3f9a1c2e  get_refund                refund request, legal threat: lawyer

> .venv\Scripts\python -m triage.cli review 3f9a1c2e --action edit --text "We have issued your refund today. ShopNest Support"
Ticket:   3f9a1c2e
...
Status:   edited_and_sent

Reply:
We have issued your refund today. ShopNest Support
```

## HTTP API (FastAPI)
```powershell
.venv\Scripts\python -m uvicorn triage.api:app --reload
```
Interactive docs: http://127.0.0.1:8000/docs. Code: [api.py](../src/triage/api.py).

| Method and path | Body | Result |
|---|---|---|
| `POST /tickets` | `{"message": "..."}` | 201 with the ticket (status `pending_review` if risky) |
| `GET /tickets/{id}` | | the ticket, or 404 |
| `GET /tickets?status=pending_review` | | the review queue, newest first (omit `status` for all tickets) |
| `POST /tickets/{id}/review` | `{"action": "approve" \| "edit" \| "reject", "text": "..."}` | the reviewed ticket; 404 unknown id, 409 not waiting for review, 422 bad body (e.g. `edit` without `text`) |

From PowerShell:
```powershell
$t = Invoke-RestMethod -Method Post http://127.0.0.1:8000/tickets -ContentType application/json -Body '{"message": "Refund me or I will sue"}'
Invoke-RestMethod "http://127.0.0.1:8000/tickets?status=pending_review"
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/tickets/$($t.ticket_id)/review" -ContentType application/json -Body '{"action": "approve"}'
```

## In LangSmith
Each ticket's id is sent as `thread_id` metadata, so its `submit` trace and its later
`review` trace are grouped in your project's **Threads** tab. The `review` trace has no
model calls: just `human_review`, `finalize` and the `create_support_record` tool.

## Limitations
- **No authentication.** Anyone who can reach the API can submit and review tickets. It is a
  local demo; keep it on `127.0.0.1`.
- **SQLite and one process.** One SQLite file and one server process are fine for a demo,
  but they are not built for many agents or reviewers working at once.
- **Production** would use a shared database checkpointer (e.g. `PostgresSaver`), real
  authentication with reviewer identities, and a queue to hand out tickets for review.
- Listing tickets scans every checkpoint in `triage.db`; a real system would keep a
  separate tickets table.
