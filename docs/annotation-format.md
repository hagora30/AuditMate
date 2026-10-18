# AuditMate: Annotation Format Specification

Status: draft v0.2. Companion to `arabic-generator-requirements.md`.

## 1. Principles

- Ground truth is produced from generator state, never from OCR output.
- Extraction labels and reconciliation labels are stored separately.
- Labels are entity-level; token-level tags are derived at training time.
- Canonical values and rendered surface strings are both stored, and are validated
  semantically rather than by string equality.
- Label availability is explicit: unknown labels are never encoded as empty values.

## 2. Per-document annotation (`annotations/<doc_id>.json`)

Used by the extraction benchmark only. The example below is truncated: it annotates
three header fields and one line-item row. Generated documents annotate every field
of their document type.

```json
{
  "format_version": "0.2",
  "doc_id": "inv_000123",
  "doc_type": "invoice",
  "transaction_id": "txn_000045",
  "meta": {
    "language_config": "bilingual-labels",
    "template_id": "tpl_07",
    "font_id": "font_03",
    "digit_script": "arabic-indic",
    "number_format": "arabic_marks",
    "date_format": "dmy",
    "render_mode": "scan",
    "degradation_level": "moderate",
    "seed": 123
  },
  "label_coverage": {
    "words": "ground_truth",
    "annotated_fields": ["invoice_number", "invoice_date", "total"],
    "line_items": "partial"
  },
  "pages": [
    {"page": 0, "width": 1654, "height": 2339, "image": "images/inv_000123_p0.png"}
  ],
  "words": [
    {"id": "w0001", "page": 0, "text": "INV-2026-0123", "bbox": [1180, 210, 1420, 246],
     "script": "latin", "block_id": "b01", "line_id": "l01", "reading_order": 1, "role": "value"},
    {"id": "w0002", "page": 0, "text": "٠٣/٠٣/٢٠٢٦", "bbox": [1180, 260, 1400, 296],
     "script": "digits", "block_id": "b01", "line_id": "l02", "reading_order": 2, "role": "value"},
    {"id": "w0003", "page": 0, "text": "ورق", "bbox": [1300, 900, 1380, 936],
     "script": "ar", "block_id": "b04", "line_id": "l09", "reading_order": 3, "role": "value"},
    {"id": "w0004", "page": 0, "text": "A4", "bbox": [1240, 900, 1290, 936],
     "script": "latin", "block_id": "b04", "line_id": "l09", "reading_order": 4, "role": "value"},
    {"id": "w0005", "page": 0, "text": "٢", "bbox": [980, 900, 1010, 936],
     "script": "digits", "block_id": "b04", "line_id": "l09", "reading_order": 5, "role": "value"},
    {"id": "w0006", "page": 0, "text": "٣٥٠٫٠٠", "bbox": [210, 1880, 338, 1912],
     "script": "digits", "block_id": "b06", "line_id": "l14", "reading_order": 6, "role": "value"}
  ],
  "fields": {
    "invoice_number": {"value": "INV-2026-0123", "surface": "INV-2026-0123", "word_ids": ["w0001"]},
    "invoice_date": {"value": "2026-03-03", "surface": "٠٣/٠٣/٢٠٢٦", "word_ids": ["w0002"]},
    "total": {"value": "350.00", "surface": "٣٥٠٫٠٠", "word_ids": ["w0006"]}
  },
  "line_items": [
    {"row": 0, "page": 0, "line_keys": ["item_02"],
     "cells": {
       "description": {"value": "ورق A4", "surface": "ورق A4", "word_ids": ["w0003", "w0004"]},
       "quantity": {"value": "2", "surface": "٢", "word_ids": ["w0005"]}
     }}
  ]
}
```

Conventions:
- `bbox` is `[x0, y0, x1, y1]` in image pixels, origin top-left, axis-aligned. After
  geometric degradation (rotation, perspective) it is the axis-aligned bound of the
  transformed word quadrilateral.
- `role` is `value`, `label` (text naming a field, for example "Total") or `other`.
- `script` is `ar`, `latin`, `digits` or `mixed`.
- A word belongs to at most one field or one line-item cell.
- `reading_order` is the logical reading order (see 2.2). `block_id` and `line_id`
  record the visual grouping.
- Canonical values: decimals as strings, dates in ISO 8601, currency as ISO code.
- `line_keys` appears only in ground truth, never on the rendered document (see 2.4).

### 2.1 Word segmentation policy

A word is a maximal run of non-whitespace characters in the string as the generator
draws it.
- No morphological segmentation: Arabic clitics and prefixes stay attached.
- Numbers with separators or sign are one word (`1,250.00`, `١٢٫٥٠`).
- A currency mark attached to an amount without whitespace belongs to the same word;
  with whitespace it is a separate word.
- Identifiers containing hyphens, slashes or dots are one word.
- Punctuation with no preceding space stays attached to its token (`Total:`).
- A token mixing scripts without whitespace is one word with `script: "mixed"`.

OCR engines segment differently, so word identifiers are never matched between ground
truth and OCR output. OCR-based runs are scored by field value (see 2.3). Word-level
metrics apply only to runs on ground-truth words. OCR words may be aligned to
ground-truth words by box overlap for diagnostics only.

### 2.2 Reading order

`reading_order` is the logical order, that is, the order of the source text, not the
left-to-right pixel position.
- Within a line, words follow the logical order of the line's source string. In an
  Arabic line the first word is the rightmost; embedded Latin runs and numbers keep
  their internal left-to-right order.
- Blocks (header, parties, table, totals) are ordered top to bottom. Side-by-side
  blocks follow the template's base direction (right to left for RTL templates).
- Tables are read row by row, columns in logical column order (in an RTL template the
  first logical column is the rightmost). A multi-line cell stays contiguous.
- `line_id` and `block_id` allow any other ordering (for example left-to-right by
  position) to be derived. Which ordering is fed to a model is a model-input choice,
  evaluated later.

### 2.3 Canonical and surface values

Validation is semantic, not string equality. Two normalisation levels exist:
- Validation normalisation (the validator): digit-script conversion (Arabic-Indic to
  Western), Arabic decimal and thousands marks mapped to `.` and removed, whitespace
  collapse, Unicode NFKC, removal of tatweel (U+0640) and bidirectional control
  characters.
- Scoring normalisation (evaluation): may be more lenient (for example diacritics and
  letter-variant folding). Defined in the evaluation specification. It never modifies
  stored values.

Rules by value type:
- amount, quantity: the surface, after removing currency tokens, parses to a Decimal
  equal to the canonical value under the declared number format;
- rate: as for amounts. The canonical value is the percentage figure: `14` means 14%,
  not `0.14`;
- date: the surface parses, under the declared date format, to the canonical ISO date;

Declared formats and ambiguity:
- `meta.number_format` is `dot_decimal` (1,250.50), `comma_decimal` (1.250,50) or
  `arabic_marks` (١٬٢٥٠٫٥٠). `meta.date_format` is `dmy`, `mdy`, `ymd` or `textual`.
  The generator always declares both.
- When declared, parsing is strict: a surface that is not valid under the declared
  format is a mismatch.
- When undeclared (real data), a surface with several readings ("1,250", "03/04/2026")
  is reported as ambiguous, as a warning. The validator never selects a reading, and
  the canonical value is treated as unverified.
- Adapters for real data leave an ambiguous field out of `annotated_fields` (unknown)
  instead of choosing a canonical value.
- Unambiguous surfaces are verified without a declaration.
### 2.4 Line keys

`line_keys` is a list of transaction-level item identifiers on each row (for example
`item_02`). A key identifies an item in the transaction, not a row position.
- one-to-one: one key on one row in each document;
- split (an ordered line delivered or invoiced in parts): several rows share a key;
- merged (several items on one row): the row lists several keys;
- extra: a row whose key appears in only one document;
- missing: a key absent from a document.

Relation labels in the transaction file and the scoring of matching are defined in the
reconciliation benchmark specification. Line keys never appear on rendered documents
and are absent from real-data annotations.

### 2.5 Label coverage

Each annotation carries `label_coverage`:
- `words`: `ground_truth`, `ocr_derived` or `absent`;
- `regions`: `annotated`, `partial` or `absent` (default `absent`).
- `annotated_fields`: field names whose labels are authoritative for this document;
- `line_items`: `annotated`, `partial` or `unknown`.

Rules:
- A field listed in `annotated_fields` but absent from `fields` is annotated as not
  present: predicting a value for it is a false positive.
- A field not listed is unknown. It is excluded from scoring and ignored by training
  targets.
- `line_items: annotated` means the row list and the cells present are complete; an
  empty list means the document has no line items.
- `line_items: partial` means only the rows and cells present are authoritative;
  absent rows and cells are unknown and not scored.
- `line_items: unknown` excludes line-item metrics for the document.
- Null values never encode "unknown".
- Metrics are computed only over (document, field) pairs in `annotated_fields`, and
  coverage counts are reported beside every metric.

### 2.6 Regions (detection-style real data)

Some real datasets annotate regions without text (CORU/Receipt: boxes with a class and
no transcription). `regions` is a separate list from `words` and `fields`:

```json
"regions": [{"id": "r0001", "page": 0, "bbox": [112, 340, 560, 402], "label": "Merchant"}]
```

- `bbox` follows the convention of words. Source formats are converted (COCO
  `[x, y, width, height]` becomes `[x, y, x + width, y + height]`).
- `label` is the source's class name, kept exactly as spelled by the source. Mapping to
  AuditMate fields belongs to the dataset adapter documentation.
- Regions carry no value or surface. They are scored by localisation (IoU) and label.
- `partial` coverage: a missing region is unknown, never a confirmed absence. Recall is
  measurable; precision is not, because an unmatched prediction may be unannotated.
- `annotated` coverage: a missing region is a confirmed absence; recall and precision
  are both measurable.
- `doc_type: "receipt"` is used only by real-data adapters. It has no text-valued header
  fields or line-item columns. Its region labels are `Merchant`, `date`, `total`, `no`
  and `item`.

## 3. Field vocabularies

Invoice header: invoice_number, invoice_date, due_date, po_number, vendor_name,
vendor_address, buyer_name, buyer_address, currency, subtotal, tax_total, total.

Purchase order header: po_number, po_date, vendor_name, buyer_name, currency, total,
requested_delivery_date.

Delivery record line items use description, quantity (the ordered quantity, optional),
quantity_delivered (the quantity delivered in this shipment), unit and sku. They carry no
price columns. A delivery record describes one shipment; a transaction may have several.
sku is the preferred matching key across documents; the fallback when it is missing is
defined in the reconciliation benchmark specification. The canonical value of tax_rate is
the percentage figure.

## 4. Transaction file (`transactions/<transaction_id>.json`)

Used by the reconciliation benchmark only. This specification defines the envelope:
`transaction_id`, `benchmark_version`, the identifiers of the documents belonging to
the transaction (invoice, purchase order, delivery records), and the true-state item
table keyed by `line_keys`. The discrepancy taxonomy, legitimate-difference rules,
line-match relation types, clean cases and metrics are defined in
`reconciliation-benchmark-spec.md`. Extraction annotations never contain discrepancy
labels.
Requirements carried to the benchmark specification:
- Partial deliveries are legitimate. A delivered quantity below the ordered quantity is
  not a discrepancy by itself; comparison uses the cumulative delivered quantity across
  all delivery records of the transaction.
- A transaction may have several delivery records (`documents` lists them).
- Matching key: sku first. When sku is missing or conflicting, a fallback (for example
  normalised description, unit and unit price) applies, and fallback matches are
  recorded as such.
- Ordered quantity and per-shipment delivered quantity are distinct and never conflated.
## 5. Split manifest (`splits.json`)

Maps each `doc_id` to a split (train, validation, test) together with its grouping
keys: template_id, font_id, name-pool id, degradation level, transaction_id.
Held-out templates, fonts and name pools appear only in test. All documents of one
transaction go to the same split.

## 6. Real-data adapter

Real Arabic data (CORU) is converted to the word and box format where its annotations
allow, using `label_coverage` to state what is available: `words` is `ground_truth`
only where the source provides boxes with text; `annotated_fields` lists only fields
the source annotates (to be confirmed after inspection); `line_items` is `unknown`
unless item annotations link to boxes. Real data is used for OCR evaluation and
qualitative extraction checks.
Real-data fields whose surface is ambiguous without a declared format are left out of `annotated_fields`.
CORU/Receipt category ids 0 to 4 map to `Merchant`, `date`, `total`, `no` and `item`
(the order of `labels.txt`; consistent with the observed box statistics, not confirmed
visually). Coverage is `partial`, because singleton classes are missing from 6% to 29% of
images and it is not stated whether a missing box means absent or unannotated.
OCR lines from non-receipt sources and lines containing `<` are excluded.

## 7. Derived formats (computed, not stored)

- Boxes normalised to 0-1000 for layout models.
- BIO token tags from `fields` and `line_items`; unknown labels are ignored.
- Target JSON for generative models.

## 8. Open decisions

Final field list per document type; handling of tables that span pages; whether to
store word quadrilaterals in addition to bounding boxes; scoring normalisation details
(evaluation specification); CORU field mapping after inspection.