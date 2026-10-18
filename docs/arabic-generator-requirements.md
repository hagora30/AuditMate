# AuditMate: Requirements for the Bilingual Synthetic Document Generator

Status: draft v0.1. Scope: invoices, purchase orders and delivery records.

## 1. Purpose

The generator produces the primary training and evaluation data. A survey of public
datasets (October 2026) identified no Arabic invoice dataset with field-level and
line-item annotations: FATURA is English only; CORU/ReceiptSense contains receipts;
AMuRD contains item-level text under a non-commercial license; the Humans in the Loop
Arabic Documents set has no field labels. No public source links invoices, purchase
orders and delivery records.

## 2. Language configurations

Each document is assigned one configuration:
- `ar`: Arabic labels and Arabic entity names
- `en`: English labels and English entity names
- `bilingual-labels`: Arabic and English labels on the same document
- `mixed-content`: labels in one language, entity names and descriptions in the other

Proportions are configurable. Defaults are set after inspecting CORU's reported
language mix (53.6% Arabic, 26.2% English, 20.3% mixed).

## 3. Rendering requirements

- R1. Correct Arabic letter shaping and bidirectional ordering, using a text-shaping
  engine. Each template is checked visually on a review sheet before bulk generation.
- R2. Right-to-left layouts in Arabic templates, including mirrored column order.
- R3. At least four Arabic-capable open-license fonts, covering naskh-style and sans
  styles. The license of each font is verified and logged.
- R4. Both output forms: digital PDF with a text layer, and rasterised scan images.
- R5. Risk: text extracted from PDFs containing shaped Arabic may be reordered or
  returned as presentation-form characters. Phase 3 measures this. Ground truth is
  never derived from the PDF text layer.

## 4. Numerals, dates and currency

- Digit scripts: Western (0-9) and Arabic-Indic (٠-٩), per document and mixed within a
  document at a configurable rate.
- Separators: dot/comma conventions and the Arabic decimal (٫) and thousands (٬) marks.
- Currency: ISO code, symbol or abbreviation, and Arabic word forms (for example
  EGP, ج.م, جنيه مصري), placed before or after the amount. The initial currency set
  is a configuration decision.
- Dates: Gregorian only (Hijri is out of scope). Numeric formats in either digit
  script, and month names in Arabic and English.

## 5. Entities and content

- Vendor, buyer, address and product pools are curated by us in Arabic and English.
  Real business names and tax identifiers are not reproduced.
- The same entity may appear in Arabic script in one document and in Latin script in
  another (relevant to cross-document matching).
- Identifiers (invoice, PO, delivery numbers) mix prefixes, Latin letters and digits.
- Line items: variable count; descriptions in Arabic, English or mixed; optional unit,
  SKU, discount and per-line tax; multi-line descriptions; multi-page tables with
  repeated headers.
- Tax: configurable rates, document-level or per-line, with documented rounding modes
  (needed for legitimate-difference cases in the reconciliation benchmark).

### 5.1 Product vocabulary

- Development pool: `IE/train.csv` from CORU, used as a source of vocabulary and
  description patterns (mixed Arabic-English names, units, pack sizes).
- Held-out pool: `IE/test.csv`, reserved exclusively for the test split of generated
  documents. Rows whose normalised name, with or without numbers, appears in the
  development pool are removed first. The held-out CSV is a vocabulary source, not an
  independent evaluation set: it comes from the same dataset, annotation process and
  distribution as the training CSV. Measured overlap (October 2026): 11.7% of test names are identical to a train name and
  15.7% after removing numbers; 1,264 of 1,500 test rows have no match in train; 69.9% of
  distinct test brands also appear in train; 88.9% of test token occurrences appear in
  train. The held-out pool therefore guards against memorised product strings, not against
  unseen vocabulary or brands. Brand-disjoint rows are reported separately.
- Product names are never used as vendors or buyers.
- The IE data covers groceries only (26 classes). It is supplemented with synthetic
  non-grocery products curated by us (for example office supplies, electronics,
  cleaning and packaging materials, building and spare parts, and services), split into
  development and held-out pools in the same way.

## 6. Layout diversity

- Template variation axes: header placement, logo, table style, column order, totals
  block position, stamp and signature regions, footer notes, paper size.
- A subset of templates is reserved for testing and is never used in training or tuning.
- Further held-out axes: at least one font family, and vendor and product name pools
  disjoint from training.
- Template counts are initial proposals, revised after the sample review.

## 7. Degradation

- Levels: clean, mild, moderate, severe.
- Operations: rotation and skew, perspective, blur, noise, JPEG compression,
  contrast change, stamps or ink overlapping text, fold and shadow effects.
- All parameters are recorded per document.

## 8. Ground truth per document

(a) canonical values (decimal amounts, ISO dates); (b) surface strings as rendered;
(c) word-level boxes with text, reading order and script tag; (d) field assignment per
word; (e) line-item row and cell structure; (f) metadata: language configuration, number format, date format
template id, font id, digit script, degradation level, random seed.
Ground truth comes from generator state, never from OCR. The exact format is defined in
the annotation-format specification.

## 9. Cross-document linkage

Each transaction has an identifier and a true state. The invoice, purchase order and
delivery record are rendered from it with explicit links (PO number on the invoice,
delivery reference). Injected discrepancy types and clean and legitimate-difference
cases are specified in the reconciliation benchmark document.

## 10. Evaluation requirements

- OCR is evaluated separately from extraction: character and word error rate on
  synthetic data and on CORU's OCR test split (real Arabic).
- Information extraction is evaluated twice: on ground-truth words (isolates the
  extractor) and on OCR output (measures error propagation).
- Splits hold out templates, fonts and name pools.
- Synthetic data is never the only evidence. CORU provides real Arabic evaluation;
  its documents are receipts, not invoices, and results are reported as such.

## 11. Threats to validity

Synthetic distributions are narrower than real ones; fonts, templates and name pools
are limited and our own; PDF text-layer behaviour for Arabic is unverified; the real
evaluation data are receipts. These are disclosed in the README and the evaluation report.

## 12. Open decisions

Language-mix proportions; template count; currency set; inclusion of handwriting and
stamps; Arabic OCR engine candidates (Phase 3).