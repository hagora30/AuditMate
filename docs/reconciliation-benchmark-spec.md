# AuditMate: Reconciliation Benchmark Specification

Status: draft v0.1. Companion to `annotation-format.md` (sections 2.4 and 4) and
`arabic-generator-requirements.md`.

## 1. Purpose and scope

The benchmark measures the deterministic reconciliation engine on linked purchase orders,
delivery records and invoices. It is separate from the extraction benchmark: it uses
transaction files and, for engine input, either ground-truth canonical values or the
output of the extraction model. No public dataset provides linked documents with labelled
discrepancies, so all transactions are synthetic. Results do not establish real-world
performance.

## 2. Transaction structure

A transaction has one purchase order, zero or more delivery records (one per shipment)
and one or more invoices. Each document has an annotation file (annotation-format.md).
The transaction file lists the documents and records the true state.

## 3. Transaction file (`transactions/<transaction_id>.json`)

```json
{
  "transaction_id": "txn_000045",
  "benchmark_version": "0.1",
  "seed": 45,
  "documents": [
    {"doc_id": "po_000045", "doc_type": "purchase_order"},
    {"doc_id": "dlv_000045a", "doc_type": "delivery_record"},
    {"doc_id": "inv_000123", "doc_type": "invoice"}
  ],
  "vendor": {"name": "...", "aliases": ["..."]},
  "currency": "EGP",
  "items": {
    "item_01": {
      "description": "...", "sku": "SKU-1001", "unit": "ream", "origin": "ordered",
      "unit_price": "25.00", "ordered_quantity": "10",
      "delivered": {"dlv_000045a": "4"},
      "invoiced": {"inv_000123": "4"}
    }
  },
  "tolerances": {
    "line_amount": "0.01", "document_sum_per_line": "0.01",
    "unit_price": "0.01", "quantity": "0"
  },
  "clean": false,
  "discrepancies": [
    {"id": "d1", "type": "price_differs_from_po", "document": "inv_000123",
     "location": "line_items[0].cells.unit_price", "item_key": "item_01",
     "true_value": "25.00", "document_value": "27.50", "compound": false}
  ],
  "legitimate_differences": [
    {"type": "partial_delivery", "documents": ["po_000045", "dlv_000045a"],
     "item_key": "item_01"}
  ]
}
```

- `clean` is true only when there are no discrepancies and no legitimate differences. The
  composition class (clean, legitimate-only, discrepancy) is derived from the records and
  the flag must agree with it.
- `location` is `fields.<name>` or `line_items[<row>].cells.<column>`, where `<row>` is the
  annotation's row number (not the list position).
- `ordered_quantity` is absent for items with `origin: unordered`.

- `items` is the true state before any injection. `origin` is `ordered` or `unordered`
  (an item invoiced or delivered without a purchase order line). Keys equal the
  `line_keys` used in the annotation files.
- `unit_price` is the agreed price (the purchase order price). `delivered` and
  `invoiced` give the true quantity per delivery record and per invoice.
- A discrepancy perturbs a document relative to the true state. `true_value` is the value
  the true state implies; `document_value` is the injected value.
- Isolation: the generator recomputes dependent values so that an injected discrepancy
  violates exactly one rule (for example a changed unit price keeps the line total
  consistent with that price). Transactions with several injections are allowed.
  `compound: true` marks an injection whose effect interacts with another injection.

## 4. Matching

Line matching links rows across documents. The relations derive from `line_keys`:
- one-to-one: one row per document for the item;
- split: several rows in one document share the item (for example two shipments, or one
  ordered line invoiced in parts);
- merged: one row lists several item keys;
- extra: a row whose item has `origin: unordered`;
- missing: an item with no row in a document.

Matching basis: the normalised SKU is the preferred key. When the SKU is missing on
either side, or both SKUs are present and differ, a fallback applies, based on normalised
description, unit and unit price within tolerance. The engine reports the basis for every
match (`sku` or `fallback`); fallback matches are lower confidence. The similarity
measure of the fallback is an engine design decision. The benchmark contains cases that
only the fallback can resolve (missing SKU, description wording or script differing).

## 5. Quantities

- Ordered quantity: from the purchase order. Delivered quantity: per delivery record
  (per shipment). Cumulative delivered quantity: the sum over all delivery records of the
  transaction. Invoiced quantity: per invoice row.
- Quantities are compared after unit conversion through the shipped conversion table
  (for example 1 dozen = 12 pieces, 1 kg = 1000 g, 1 l = 1000 ml). Other conversions are
  out of scope.
- Dates: invoice-versus-purchase-order dates are evaluated (`invoice_before_po`).
  Invoice-versus-delivery timing, and delivery dates generally, are deferred to a later
  version because they need clear shipment-to-invoice matching rules.

## 6. Tolerances (defaults, configurable per transaction)

- Line amounts (line total, line tax): 0.01 absolute.
- Document sums (subtotal, tax total, grand total): 0.01 multiplied by the number of
  lines.
- Unit price against the purchase order: 0.01 absolute.
- Quantity: exact, after unit conversion.

Differences within tolerance are legitimate rounding differences.
All comparisons use Decimal. A difference equal to a tolerance is within it; anything
larger is beyond it. Tolerances are configurable per transaction (`tolerances`), and the
tests cover values at and just beyond each boundary.

## 7. Discrepancy taxonomy

| Type | Group | Definition |
|---|---|---|
| `qty_invoiced_exceeds_delivered` | Quantity | Invoiced quantity exceeds the cumulative delivered quantity. Includes invoiced items with no delivery (cumulative delivered 0). |
| `qty_delivered_exceeds_ordered` | Quantity | Cumulative delivered quantity exceeds the ordered quantity. |
| `price_differs_from_po` | Price | Invoice unit price differs from the purchase order price beyond tolerance. |
| `line_total_error` | Arithmetic | Quantity multiplied by unit price differs from the line total beyond tolerance. |
| `subtotal_error` | Arithmetic | The sum of line totals differs from the subtotal beyond tolerance. |
| `tax_error` | Arithmetic | The tax total differs from the tax implied by the line rates beyond tolerance (where rates are stated). |
| `grand_total_error` | Arithmetic | Subtotal plus tax differs from the total beyond tolerance. |
| `duplicate_invoice` | Reference | Two invoices of the same vendor share an invoice number, or share the purchase order and identical line content. |
| `item_not_on_po` | Reference | An invoice row refers to an item with `origin: unordered`. |
| `vendor_mismatch` | Reference | Vendor identity differs between documents after alias and script normalisation. |
| `currency_mismatch` | Reference | Currency differs between documents. |
| `invalid_po_reference` | Reference | The purchase order number on an invoice or delivery record matches no purchase order of the transaction. |
| `invoice_before_po` | Reference | The invoice date precedes the purchase order date. |
| `sku_conflict` | Reference | Two rows matched by fallback carry different SKUs. |

A transaction can yield several findings when several rules are genuinely violated;
findings are independent and scored separately. Applicable documents: `qty_delivered_exceeds_ordered`
only in delivery records; `line_total_error` in invoices and purchase orders;
`vendor_mismatch` and `currency_mismatch` in any document; `invalid_po_reference` and
`sku_conflict` in invoices and delivery records; every other type in invoices only.
Items with `origin: unordered` are evaluated only for `item_not_on_po`; quantity rules
are not applied to them.

## 8. Legitimate differences (must not be flagged)

| Type | Description |
|---|---|
| `partial_delivery` | Delivered quantity is below the ordered quantity and invoiced quantity does not exceed the cumulative delivered quantity. |
| `multi_shipment` | The delivered quantity is spread over several delivery records. |
| `partial_invoicing` | Invoiced quantity is below the cumulative delivered quantity. |
| `rounding_within_tolerance` | Differences within the tolerances of section 6. |
| `unit_conversion` | Quantities differ only by a conversion in the shipped table. |
| `vendor_script_variant` | The same vendor appears in Arabic script in one document and in Latin script in another (declared in `vendor.aliases`). |
| `description_variant` | Wording or language of the description differs while the SKU matches. |
| `split_line`, `merged_line` | Matching relations of section 4. |

Each occurrence is recorded in `legitimate_differences`. These records are the hard
negatives of the benchmark.

## 9. Composition

Transactions fall into three classes: clean, legitimate-differences-only, and with at
least one discrepancy. The proportions are configuration values; the initial proposal is
30%, 30% and 40%. Every discrepancy type occurs in the training, validation and test
splits, and every legitimate-difference type occurs in the clean and legitimate-only
classes of all splits.

## 10. Splits

All documents of a transaction belong to the same split. Test transactions use held-out
templates, fonts, product and vendor pools (annotation-format.md, section 5). The
benchmark reuses the split manifest.

## 11. Evaluation protocol

Two runs:
- Run A: the engine reads ground-truth canonical values. This isolates the engine.
- Run B: the engine reads the extraction model's output after normalisation. The gap
  between A and B measures error propagation from extraction.

A finding is a triple (type, document, location). It is a true positive if it matches an
injected discrepancy of the same type at the same document and location; duplicate
findings are merged. Every other finding is a false positive. Reported metrics:
- precision, recall and F1 per discrepancy type and overall;
- false-alarm rate: findings per transaction on clean transactions, and separately on
  legitimate-differences-only transactions;
- matching accuracy (link F1), overall and by basis (`sku` or `fallback`);
- confidence intervals by bootstrap over transactions.

The investigation agent is evaluated separately: whether its report assigns findings to
"confirmed" or "uncertain" correctly, and whether it cites correct evidence.

## 12. Threats to validity

- The generator defines the labels and the engine implements the same rules, so Run A
  can approach perfect scores. Run B and the legitimate-difference cases are the
  informative measurements. The injection code and the engine are implemented as
  separate code paths.
- Real procurement practice has credit notes, returns, discounts, partial invoicing
  policies and tolerances that differ by organisation. None of these is modelled in v0.1.
- Synthetic transactions are cleaner than real ones.

## 13. Open decisions

Timing rules (invoice date against delivery dates); credit notes and returns; discounts;
multi-currency conversion; tolerance values; composition proportions; whether duplicate
detection covers near-duplicates; the fallback matching measure.

## 14. Implementation notes

`src/auditmate/reconciliation.py` accepts observed documents, canonical Decimal
strings and ISO dates, and configured tolerances. It does not consume item truth,
discrepancies or annotation `line_keys`. The adapter projects fields and cells;
the evaluator alone reads labels and scores exact finding triples. The evaluator
passes declared vendor aliases as reference configuration. Operational callers
must supply independently verified aliases.

SKU matching takes priority. Fallback requires a unique exact normalized
description with compatible available unit and price. Split rows aggregate by PO
row. Merged rows require explicit observed quantity allocations to PO rows;
the annotation schema cannot supply them, so unallocated merges require review.
The engine's explicit table converts count, mass and volume quantities and unit
prices. Unknown units only compare to the same unit.

G7 may omit SKU, unit or tax rates. Missing units prevent quantity comparison;
missing rates prevent tax verification. The generator can change quantity
without recomputing line totals, so independent arithmetic findings may accompany
a quantity finding. Some injected extra items reuse a description and lack a SKU;
these cannot reliably be distinguished from split lines. No label-based suppression
is applied. These limitations affect recall and review volume.

Run `python -m auditmate.reconciliation_eval ROOT --splits ROOT/splits.json --split
validation` for canonical Run A. The development CLI permits only train and
validation. It reports per-type and overall scores, matching, false alarms and
transaction bootstrap intervals. Run B requires an external normalized extraction
adapter; it does not run OCR. Keep the held-out split untouched until a separately
authorized final evaluation.

### Error analysis and freeze

The original taxonomy, tolerances and exact triple scoring remain unchanged.
`reconciliation_audit.py` inventories development errors and distinguishes
rule-specific review from silent misses. Reviewed misses still count as false
negatives for strict recall. A review is not a correct finding. Audit categories
are triage hypotheses; review the evidence and rationale for individual cases.

G7 omits SKU/unit in compact templates and tax rates when the tax column is
absent. These are realistic document omissions; request review when a rule
cannot be verified. Do not impute from truth. G7 quantity injection can leave
line totals unchanged, and extra-item injection can copy an ordered item. The
single injected label then omits secondary violations or asserts unobservable
origin. Do not change G7. A future dataset version should recompute dependent
amounts and include independently distinguishable extra items, while retaining
hard ambiguous cases for review. Repeated rows may represent legitimate splits;
their origin requires evidence beyond repeated text or SKU.

The frozen runner hashes code, this specification and the split manifest. It
creates a consumed marker before scoring `test_seen`; interruption also consumes
the attempt. Keep the freeze file and marker together. The development CLI
cannot select the held-out split. Run B remains a separate future measurement.
