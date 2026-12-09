# BillShield data model

Structured facts live in D1 (SQLite) rows; image bytes live in R2 under a key
stored on the bill row. There is no other persistence. All tables carry
`owner_sub`, so every query is scoped to the signed-in subject.

Schema is created idempotently by `ensureSchema()` in
[`src/worker/db.ts`](../src/worker/db.ts) on the first request of each isolate —
D1 has no migration runner in this project. New statements are appended; an
existing statement is never edited in place once deployed.

## Relationship map

```mermaid
erDiagram
    bills ||--o{ bill_lines : "1:N, source bill per line"
    bills ||--o{ promise_groups : "1:N"
    promise_groups ||--o{ promise_versions : "1:N, effective_date orders history"
    bill_lines }o--|| promise_groups : "promise_group_id or wording match (suggest only)"
    bills ||--o{ bill_messages : "1:N, draft + final text + evidence snapshot"
    bill_messages ||--|| messageline_item : "1:1, message_id unique"
    messageline_item }o--|| bill_lines : "N:1, the line addressed"
    messageline_item }o--|| bills : "N:1, bill_id for fast listing"
    research_golden_pairs }o--|| bills : "references bill"
    research_golden_pairs }o--|| bill_lines : "references line"
    research_golden_pairs }o--o| promise_versions : "references promise version"
    research_golden_pairs }o--o| bill_messages : "references message"
    bills ||--o| files_r2 : "file_key → R2 object (redacted JPEG only)"
    users ||--o{ bills : "owner_sub on every row"
```

Written map (same graph in prose):

- `bills` 1 → N `bill_lines` — every line keeps the bill it came from
  (`bill_id`) and its `position` on it.
- `bills` 1 → N `promise_groups` 1 → N `promise_versions` — a promise is a group
  (label, scope `line|total`, suggested `line_match` wording); each change is a
  new version row with `effective_date`, `source`, `source_date`, `tax_inclusive`.
  Nothing overwrites: history is the row set.
- `bill_lines.promise_group_id` optionally pins a line to a promise explicitly;
  otherwise wording similarity only *suggests* a match, and the suggestion is
  never stored as a fact.
- `bills` 1 → N `bill_messages` (draft text, final text, tone, origin
  `template|ai|edited`, model, `evidence_json` snapshot) and each message is
  joined to its line by **`messageline_item`** — 1:1 (`message_id` unique) with
  `line_id`, `bill_id`, `sent`, `sent_at`, `channel`, `draft_word_count`,
  `final_word_count`, `words_changed`.
- `research_golden_pairs` references `bill_id` + `line_id` + optional
  `promise_version_id` + optional `message_id`, plus `label` (P01…),
  `masked_confirmed` and `notes`. `research_sessions` holds classmate/stranger
  sessions with anonymous `label`, `consented`, `sent`, `words_changed`,
  `missed_line`, `surprise`. `research_checklist` is `owner_sub + item_key +
  done_at`.
- `ai_runs` records `kind`, `model`, `status`, `error_code` and timestamps —
  deliberately no prompt, no reply, no bill text.
- `bills.file_key` (plus `file_mime`, `file_bytes`, `file_width`,
  `file_height`) points at the single R2 object: the redacted, flattened JPEG.

## The three required questions

| Question | Answered by |
| --- | --- |
| Has this charge appeared on an earlier bill? | `bill_lines` joined to earlier `bills` for the same `owner_sub`, matched on description similarity and amount (`loadRecurrences` in `src/worker/billing.ts`). Demo (`is_example`) bills are excluded so fictional rows never become evidence |
| Which messages were sent, and which line did each concern? | `messageline_item` (`line_id` → message; `sent`, `sent_at`, `channel`, `words_changed`) |
| What was the user promised, and when did that promise change? | `promise_versions` per `group_id`, ordered by `effective_date`; the analysis picks the version in force on the bill date |

## Table reference

| Table | Key columns |
| --- | --- |
| `users` | `owner_sub` PK, `created_at` — placeholder row so a subject is known to the app |
| `bills` | `id`, `owner_sub`, `label`, `kind`, `currency`, `is_example`, `period_start/end`, `issue_date`, `due_date`, `payment_date`, `printed_total_minor`, `printed_taxable_minor`, `file_key`, `file_mime`, `file_bytes`, `file_width/height`, `redaction_count`, `extraction_status/source/json/warnings/model/proposed_at`, `reviewed_at`, timestamps |
| `bill_lines` | `id`, `bill_id`, `owner_sub`, `position`, `description`, `category`, `quantity`, `unit_price_minor`, `amount_minor`, `tax_rate_percent`, `late_fee`, `promise_group_id`, `override_classification/note/at`, `source`, `confidence`, timestamps |
| `promise_groups` | `id`, `owner_sub`, `bill_id`, `label`, `scope`, `line_match`, timestamps |
| `promise_versions` | `id`, `owner_sub`, `group_id`, `amount_minor`, `currency`, `tax_inclusive`, `effective_date`, `source`, `source_date`, `note`, `created_at` |
| `bill_messages` | `id`, `owner_sub`, `bill_id`, `tone`, `origin`, `model`, `draft_text`, `final_text`, `evidence_json`, timestamps |
| `messageline_item` | `id`, `owner_sub`, `message_id` (unique), `line_id`, `bill_id`, `sent`, `sent_at`, `channel`, `draft_word_count`, `final_word_count`, `words_changed`, timestamps |
| `research_golden_pairs` | `id`, `owner_sub`, `label` (P01…), `bill_id`, `line_id`, `promise_version_id`, `message_id`, `masked_confirmed`, `notes`, timestamps |
| `research_sessions` | `id`, `owner_sub`, `label`, `kind`, `consented`, `sent`, `words_changed`, `missed_line`, `surprise`, `notes`, timestamps |
| `research_checklist` | `owner_sub` + `item_key` PK, `done_at` |
| `ai_runs` | `id`, `owner_sub`, `bill_id`, `kind`, `model`, `status`, `error_code`, `created_at` |

All money is stored as an **integer minor unit** (paise/cents); all dates as
ISO `YYYY-MM-DD` strings; flags as `0/1`. The `bill_messages` table is *not*
named `messages` because the starter template owns that name with different
columns — BillShield creates no `messages`/`conversations` rows at all.

## What is deliberately not stored

- Original uploads (photo/PDF bytes) — flattened and redacted in the browser;
  only the covered raster is written to R2.
- PDF text layers, annotations, attachments, metadata; EXIF; QR/barcode payloads.
- Names, addresses, phone numbers, emails, account or reference numbers — no
  such columns exist, and free text is scrubbed before insert.
- Research participant names — only `P01`-style labels are accepted (400 otherwise).
- Prompts or model replies — `ai_runs` keeps status only.
- Bill content in logs — the worker logs only an error class and stack.
