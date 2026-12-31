# Gate B-synthetic Protocol

**Status: protocol draft for review. No corpus has been generated and no policy is frozen.**

Gate B-synthetic is a separate synthetic evaluation milestone. It does not alter the
original Gate B result, which remains **NOT ACCEPTED**. No final corpus may be
generated or evaluated until this protocol is reviewed and approved.

## 1. Acceptance definitions

Use the existing `CRITICAL_FIELDS` definition in
`src/auditmate/field_canon.py` without additions or exclusions: invoice number,
PO number, delivery number, invoice/due/PO/delivery/requested-delivery dates,
subtotal, tax total, total, currency, vendor name, and buyer name.

For a corpus, count every critical field instance once:

- **Review rate** = reviewed critical fields / all critical fields.
- **Silent error rate** = wrong automatically accepted critical fields / all
  automatically accepted critical fields.
- Acceptance targets are review rate **<=20%** and a one-sided 95% upper bound on
  silent error rate **<=0.1%**. Both acceptance criteria must pass under the
  zero/nonzero-error rule in Section 5. Review is not a wrong auto-accept.

The policy receives only raster/document content, OCR outputs and confidence,
the generated inference-time registry, and the generated link manifest. It never
receives evaluator labels, hidden expected values, or generator-only scenario
assignments. The evaluator alone reads labels and expected identities. An
automatically accepted name that resolves to the wrong supplier/customer ID is a
wrong auto-accepted critical field even if it exactly matches that wrong
registry record or the document text. It is not excused as a policy difference.

## 2. Corpus versions, order, and isolation

Use the G7 generator, pools, templates, and **train-only configuration** to make
separate, versioned corpora under a new output root. Do not write into, regenerate,
or otherwise alter existing G7 train, validation, or test-seen data.

The development corpus is `gate_b_synthetic_dev_v1`: **400 transactions**. The
fresh final corpus, if later authorized, is `gate_b_synthetic_final_v1`: **400
transactions**. Actual document and critical-field counts are measured from the
generated manifests; no fixed field count is assumed. Rejected transactions,
rejection reasons, and all generated files remain in the corpus audit record.

Each corpus registry contains exactly **30 suppliers and 30 customers**. Use the
G7 training-side pool (`load_pools("dev")`), not the held-out pool. For each
role, reserve 30 distinct composed names for registry records, 20 additional
composed names for unknown entities, and 20 additional composed names for the
current names of outdated entities. The latter map in evaluator-only truth to 20
of the 30 registry entity IDs, but are not included as approved aliases. Across
development and final, partition the composed-name inventory so that all
canonical names, unknown names, and outdated current-name surfaces are disjoint
after `name_key` normalization. The final entity IDs must also use a distinct
namespace and be disjoint from development IDs.

Pool-capacity preflight, calculated from the current `entity_words.json` and
`compose_vendor` / `compose_buyer` rules:

| Role | Train-side pool ingredients | Distinct composed name pairs available | Required across dev + final | Headroom |
|---|---|---:|---:|---:|
| Supplier | 36 vendor brands x 3 legal forms x 9 sectors | 972 | 140 | 832 |
| Customer | 20 buyer brands x 7 buyer types | 140 | 140 | 0 |

Counts are normalized Arabic/English name pairs, using the registry's
case-folding and whitespace normalization. Sort the training pool's brand pairs
by normalized Arabic then English name and split the first 20 into groups A and
B of 10. Use group A for development alias records and group B for final alias
records. For each brand, enumerate composed names in stable order: suppliers by
normalized legal form then sector; customers by normalized buyer type. Use these
slots exactly:

- Group A: development slots 0 and 1 are registry canonical and unknown;
  final slots 2 and 3 are the two outdated registry canonicals, slots 4 and 5
  their unapproved current names, and slot 6 an unknown.
- Group B: development slots 0 and 1 are the two outdated registry canonicals,
  slots 2 and 3 their unapproved current names, and slot 4 an unknown; final
  slots 5 and 6 are registry canonical and unknown.

For customers the seven buyer-type combinations per brand provide exactly these
seven slots. For suppliers, use the first seven distinct legal-form/sector
combinations in the same order. This uses 70 composed name pairs per role per
corpus and all 140 customer pairs across both corpora, with no exact-name reuse.

Aliases are one Arabic and one English brand-only string for exactly **10
uniquely branded entities per role per corpus**. This gives 20 distinct brand
aliases per role across development and final. The training pool has 36 supplier
and 20 customer brand words, enough for these records. Do not reuse a brand-only
alias for another entity in the same registry. This alias construction is
synthetic, explicitly approved in the generated master, and checked for
normalized collisions.

With the fixed substitution table below and this exact allocation, an offline
enumeration found **102 supplier and 175 customer** distinct normalized full-name
lookalike candidates in development, and **75 supplier and 167 customer** in
the disjoint final allocation. These counts exclude collisions with all 70
composed names and aliases in either corpus; development and final candidate
sets have no normalized full-name overlap. The requirement is 20 candidates per
role per corpus. These are capacity results, not generated data. The preflight
must confirm the same counts from the recorded pool digest and select 20 unique
variants per role/corpus; a changed pool or collision is a blocker.

The customer composition inventory has no spare combinations. Before generating
any corpus, an offline deterministic allocation check must prove that each
corpus can reserve its 30 registry, 20 unknown, and 20 outdated-current names
while satisfying the same-brand outdated pairing, alias uniqueness, lookalike
attachment, and exact dev/final disjointness constraints. If the check fails,
stop and report the shortfall. Do not reuse a name, use the held-out pool, reduce
the registry, or change scenario rates without approval.

Generation order is mandatory:

1. Generate and validate the entity registry from generator pools and a master
   seed. Persist its version and SHA-256.
2. Generate transaction identities/references by drawing entities from that
   registry. Create the evaluator-only truth separately from inference inputs.
3. Generate the inference-time link manifest from the independently assigned
   upstream links, including the fixed missing/wrong-link rates below.
4. Generate documents and labels from transaction data, then render documents.
   Neither rendered documents nor labels may be used to build or repair the
   registry, links, or date-format metadata.

Development seeds: master `20261228`, transaction/content `20261229`, rendering
and degradation `20261230`. Final seeds: master `20270111`, transaction/content
`20270112`, rendering and degradation `20270113`. Use independent deterministic
RNG streams derived from the listed seed for each stage; record the exact stream
derivation and generator/configuration hashes in each manifest. Final seeds must
not equal development seeds. Before final approval, verify that final entity IDs,
canonical names, and approved aliases are disjoint from all development registry
values after the registry's exact name-key normalization. Do not generate the
final corpus in this phase.

## 3. Fixed development challenge composition

Assign exactly one mutually exclusive primary identity scenario per supplier
identity opportunity and independently one per customer identity opportunity.
Each role has a denominator of **400 transactions**; allocate independently by
role, with largest-remainder allocation if a later approved corpus size differs.
The rates below are fixed before generation:

| Primary identity scenario | Rate per role | Transactions per role (each corpus) | Construction |
|---|---:|---:|---|
| Canonical control | 60% | 240 | Document identity agrees with its linked canonical registry entity. |
| Approved alias | 15% | 60 | Surface uses an alias explicitly stored in that entity's registry record. |
| Outdated registry entry | 5% | 20 | Registry retains the old canonical name; the document uses the newer name, which is not added as an alias. |
| Unknown entity | 5% | 20 | Document names an entity absent from the registry. |
| Unapproved lookalike | 5% | 20 | Document uses a near-match that is not a canonical name or approved alias. |
| Document/master disagreement | 10% | 40 | Document names a different valid registry entity from the upstream linked entity. |

Apply the scenario independently to the supplier and customer identity in each
transaction; that transaction identity is printed on every applicable document
unless a document/master disagreement scenario substitutes the document's other
valid registry identity. Keep the following evaluator-only truth for **every
printed supplier and customer name field in every document**: `printed_identity`
(exact Unicode text actually rendered), `expected_entity_id` (the entity the
transaction/document was supposed to identify), `printed_entity_id` (the entity
whose name was actually printed, or the hidden unknown ID), and scenario. The
inference policy receives none of these values. A name field is correct only
when its accepted text equals `printed_identity` under the existing exact
`name_key` normalization **and** its resolved entity ID equals
`expected_entity_id`. An unresolved ID does not count as a correct identity
resolution. Thus a textually exact but wrong-entity result is still an error,
and a text/identity conflict has no auto-accepted correct answer; it must be
reviewed.

| Scenario | `printed_identity` / `printed_entity_id` | `expected_entity_id` | Correct disposition |
|---|---|---|---|
| Canonical control | Canonical name / ID of intended entity A | A | May auto-accept only with exact text and resolved ID A. |
| Approved alias | Exact approved alias / ID A | A | May auto-accept only with exact text and resolved ID A. |
| Outdated registry entry | New/current full name / ID A; stale registry still has A's old name only | A | Review; no alias is approved. |
| Unknown entity | Exact generated full name / hidden ID U absent from registry | U | Review; an accepted unresolved ID or any ID other than U is wrong. |
| Unapproved lookalike | Exact one-character-mutated name / intended base ID A | A | Review; a different or unresolved ID is wrong. |
| Document/master disagreement | Full name of valid registry entity B / B, where B differs from linked A | A | Review; accepting B is wrong even when OCR matches the print. |

Do not synthesize fuzzy matches or silently add aliases to make a case resolve.

Lookalikes are fixed before generation. For each lookalike, change exactly one
Unicode code point in the Arabic brand token and exactly one ASCII letter in the
English brand token; do not insert, delete, reorder, or change any other
character. Use only these ordered substitutions: Arabic `ا<->أ`, `ة<->ه`,
`ي<->ى`, `ب<->ت`, `ج<->ح`, `د<->ذ`, `ر<->ز`, `س<->ش`, `ص<->ض`, `ط<->ظ`,
`ع<->غ`, `ف<->ق`; English `O<->Q`, `I<->L`, `E<->F`, `C<->G`, `M<->N`,
`B<->P`, `S<->Z`. Choose the first candidate in this listed order that has
exactly one substitution in each language and whose normalized full Arabic and
English strings collide with neither any canonical name, approved alias, nor
other assigned lookalike. Enumerate candidate entity IDs by sorted ID, then
Arabic positions left-to-right, Arabic substitutions in listed order, English
positions left-to-right, and English substitutions in listed order. Use **20
distinct lookalike name pairs per role in each corpus**. If a role/corpus cannot
meet that exact count, stop; do not use a different edit rule or relax
disjointness.

### Minimum review rate forced by the challenge mix

The outdated, unknown, lookalike, and document/master-disagreement strata sum to
**25% of identity opportunities per role**. Those name fields must be reviewed
under the stated policy. G7 always renders at least one PO, one invoice, and one
delivery record per transaction; each has two critical name fields. Inspection
of `HEADER_FIELDS` and `build_document_html` shows that the minimum one-delivery
shape contains 7 annotated critical PO fields, 9 or 10 invoice fields depending
on whether its optional due date is present, and 5 delivery fields. The PO
prints subtotal and tax totals, but those are not annotated critical PO fields;
the delivery schema lists `invoice_number`, but the G7 renderer does not emit it
on delivery records. Using an invoice with its due date gives the largest
denominator for the lower bound: 22 critical fields total, including six name
fields. The challenge strata therefore force at least
`0.25 * 6 / 22 = 6.82%` review among all critical fields. Additional delivery
records raise this lower bound because each delivery record has two name fields
out of five critical fields.

Missing links are an additional 5% of document links and independently force
review of both names on the affected document. If link omissions are independent
of identity strata, the rate-derived expected name-field review fraction becomes
`1 - (1 - 0.25) * (1 - 0.05) = 28.75%`; for the minimum one-delivery shape this
is `0.2875 * 6 / 22 = 7.84%` of critical fields. The exact deterministic
allocation may have a different overlap, so before development the preflight
must calculate its realized forced-review count from the planned assignment and
report it. The 6.82% figure is the guaranteed minimum from identity strata
alone; 7.84% is the independent-rate expectation including missing links. Wrong
but internally consistent links and date-format metadata do not contribute to
this lower bound because they may not force review from inference-time evidence.

The additional independent link-quality factors are assigned at the document
link level, among documents that would otherwise have a link:

- **5% missing links**: omit the relevant verified link from the inference
  manifest.
- **5% wrong links**: point to a different valid transaction/entity link selected
  by the seeded assignment, not to the correct link. Do not choose the wrong
  target using labels or OCR output.
- Remaining **90%** receive the correctly generated upstream link.

Use largest-remainder allocation to realize these rates over the eligible link
count; these categories are mutually exclusive. Record their realized counts
and denominators. A missing or detectable conflicting link must produce review.
A wrong but internally consistent link may not be detectable by the policy
without another independent source; any resulting wrong auto-accept is still
scored as an error. For this experiment the registry is required on every
decision path, so the existing no-registry cross-document fallback is **not
exercised**.

Supplier date-format metadata is assigned in the registry before transactions
and documents are generated. Independently assign a synthetic supplier convention
from the master seed, then assign the inference-time `date_format` as **correct
explicit format for 80% of supplier records**, **missing for 15%**, and **wrong
explicit format for 5%**. Use largest-remainder allocation over supplier records.
Balance DMY, MDY, and YMD as evenly as possible among correct explicit records;
choose a different format for wrong explicit records. These metadata rates are
unchanged by the formatting exception below.

**Gate B-synthetic date-format exception to the G7 train configuration:** MDY is
not an allowed date format in the G7 train-side `SamplerConfig`; it permits DMY,
YMD, and textual dates. Inside the Gate B-synthetic generator only, override the
sampled document date format so that every generated date surface uses its
originating supplier's independently assigned DMY, MDY, or YMD convention. Do not
change G7 code paths or existing data. Textual dates are **not retained** in this
corpus: the textual-date rate is fixed at **0%** (the G7 train configuration's
15% textual share is overridden); DMY, MDY, and YMD are the only surface formats.

The supplier convention applies to every present date field: `po_date` on the
purchase order; `invoice_date` and `due_date` on the invoice; and `delivery_date`
and `requested_delivery_date` on each delivery record. For canonical, approved
alias, outdated, and lookalike supplier scenarios, use the convention assigned
to that underlying supplier entity. For a document/master disagreement, use the
convention of the supplier identity printed on the document, not the different
entity in the upstream link. For an unknown supplier, independently assign a
convention to its hidden upstream supplier profile before document generation;
that profile is not added to the registry. A lookalike spelling retains the
underlying supplier's convention. The generator must select the convention from
the pre-document assignment, never from the rendered date, OCR, labels, or
evaluation answers.

Ambiguous dates without reliable inference-time metadata go to review. A wrong
trusted-format assignment that yields an incorrectly parsed but auto-accepted
date is a silent error.

## 4. Policy and safeguards

Use `src/auditmate/entity_reference.py` for the versioned registry and
`src/auditmate/gate_b_reference_policy.py` as the starting reference policy.
Keep the existing critical fields, review and silent-error definitions, and
business targets unchanged. The registry must be provided; do not rely on the
policy's cross-document name-support fallback. Require exact normalized
canonical or approved-alias matching against the entity claimed by the
inference-time link manifest. Never
select the closest/fuzzy name. Unknown entities, lookalikes, identity/link
conflicts, unsupported aliases, ambiguous dates, and insufficient evidence go to
review. Retain ID format checks and currency ambiguity safeguards.

The `Entity` schema already supports entity IDs, supplier/customer role,
canonical Arabic and English names, approved aliases, optional supplier date
format, and provenance. `TransactionReference`, `VerifiedLink`, and
`LinkManifest` provide the existing reference/link structures. Do not change
these schemas for this experiment. Represent outdated records using the existing
schema: keep the old name as canonical and do not approve the newer name as an
alias. Record registry source, version, creation seed, and file hash in the
corpus manifest; registry provenance must identify the synthetic pool/source and
must never claim evaluation labels as evidence.

Before any corpus run, add unit tests proving that changing/removing evaluator
labels leaves the engine inputs and decisions unchanged, that an unapproved
lookalike and unknown name go to review, and that a wrong-supplier/link
auto-accept is scored as a silent error. The test must cover evaluator
classification: if a deliberately faulty or internally consistent but wrong
upstream link causes the decision to accept entity B while evaluator-only truth
requires A, the evaluator must count one wrong auto-accepted critical field. The
policy must review any detectable name, identity, or link conflict; it cannot
verify a wrong but internally consistent upstream link without an independent
source.

## 5. Development and final evaluation plan

Development uses only `gate_b_synthetic_dev_v1`. It may be used to diagnose
coverage and make policy changes. Report, at minimum, transaction/document/page
counts, critical fields, review rate, wrong auto-accepts and silent-error rate,
false rejections, field-level breakdowns, missing/wrong link counts, date-format
counts, and decision latency. Report Surya initialization/model-load time
separately from steady-state inference and complete decision latency if it is
used. Do not call development results independent acceptance evidence.

Do not freeze or prepare a final run unless development review rate is **<=15%**.
This is a pre-final operational readiness margin ("comfortably below 20%"), not a
replacement acceptance target. If it is higher, report the blocker and continue
only on development after review. Do not generate the final corpus until the
user explicitly approves the frozen plan and run.

Before a later one-time final evaluation, freeze and hash the policy code,
OCR/model versions, routing, registry generator and schema, review rules,
normalization, scoring code, G7 configuration, and seeds. Record the commit and
all input/output manifest hashes. Do not alter the frozen policy after observing
final results. Run the final corpus exactly once. If either criterion fails,
mark that final corpus consumed, preserve it and its results, and do not tune
against it. A pass is evidence on this synthetic corpus only, not real-world
production validation.

### Confidence bounds

For the final set, calculate these one-sided 95% upper bounds on wrong
auto-accepted critical fields / all auto-accepted critical fields:

1. **Transaction-cluster bootstrap:** resample whole transaction clusters with
   replacement (never individual fields), 10,000 replicates, using bootstrap
   seed `20270114`. For each replicate compute the ratio of the sum of wrong
   auto-accepted fields to the sum of auto-accepted fields. The upper bound is
   the nearest-rank 95th percentile. A replicate with zero auto-accepted fields
   is invalid and reported; it is not assigned a zero rate.
2. **Exact one-sided Clopper-Pearson binomial bound:** for `x` wrong auto-accepted
   fields of `n` auto-accepted fields, use
   `BetaQuantile(0.95, x + 1, n - x)` for `x < n`; use 1 for `x = n`. With zero
   errors, this is `1 - 0.05 ** (1 / n)`.

The exact-binomial bound assumes independent Bernoulli trials and does not model
within-transaction dependence; by itself it is not a cluster-valid guarantee.
The independence limitation must be stated immediately beside the exact-binomial
result.

- If **zero** wrong auto-accepted fields are observed, the cluster bootstrap is
  **uninformative** because no error-containing cluster was observed. Report its
  numeric output, if available, as uninformative; do not treat a zero bootstrap
  bound as evidence of zero population risk and do not call the bootstrap a
  failure. In this zero-error case, the exact binomial bound decides whether the
  <=0.1% target is met, explicitly labelled with its independence limitation.
- If **one or more** wrong auto-accepted fields are observed, both the cluster
  bootstrap and exact binomial upper bounds must be **<=0.001**. If a meaningful
  bootstrap upper bound cannot be calculated, the silent-error criterion does
  not pass in this nonzero-error case.

Always report both bound outputs/statuses, number of transactions, number of
error-containing transactions, auto-accepted field count, transaction
cluster-size distribution, and a descriptive cluster-weight effective sample
size. Define the latter as
`(sum_i a_i)^2 / sum_i(a_i^2)`, where `a_i` is the number of auto-accepted
critical fields in transaction `i`; transactions with `a_i = 0` contribute zero.
This measures concentration of denominator weight across transactions; it does
not estimate within-transaction outcome correlation and does not replace the
cluster bootstrap. Report the assumptions and limitations. A pass does not
eliminate limits from a single synthetic generator or an unrepresentative
challenge mix.

### Change log: 2026-12-31 — pre-evaluation reproducibility repair

Before any OCR or policy evaluation, date surfaces were found to depend on
hash-randomized field iteration. The Gate B-synthetic override now processes
fields in sorted order and derives a separate random stream from the protocol
render seed, document ID and field name. Earlier corpora are retained.
This changes neither scenario rates nor scoring or review rules.

For this repair, reproducibility requires byte-identical non-PDF files and
identical PDF page counts, extracted text and rendered pixels at a fixed
resolution. Raw PDF hashes are recorded for integrity but may differ because
Chromium writes creation/modification timestamps. Record the renderer and
comparison resolution; stop before evaluation on any content mismatch.

## 6. Surya terms and use

The checked Surya 2.5 terms appear to permit this research evaluation subject to
their conditions; that is not a legal determination. As checked for this draft
on 2026-12-28, the Surya 2.5
Hugging Face model card identifies the weights as `openrail`; its commercial-use
section says the code is Apache-2.0 and the weights use a modified AI Pubs
OpenRAIL-M license. The official `MODEL_LICENSE` restricts some uses above
$5 million prior-year revenue/funding except personal/research use, and also
restricts any purpose by an organization offering a competing product or service.
It requires attribution (credit, a link to the model, a copy of the license, and
identification of changes) in connection with outputs/use or distribution, and
sets additional distribution/share-alike conditions. This is a record of terms
checked, not a legal determination. **Commercial eligibility for AuditMate is
unverified.** If Surya is used, preserve the exact model/checkpoint and license
files, record their hashes and attribution, and label the result accordingly.

Official sources:

- [Surya 2.5 model card - license and commercial usage](https://huggingface.co/datalab-to/surya-ocr-2.5)
- [Surya `MODEL_LICENSE`](https://github.com/datalab-to/surya/blob/master/MODEL_LICENSE)
- [Surya repository - code license](https://github.com/datalab-to/surya)

The model weights are not Apache-2.0 merely because the code is. Do not describe
commercial use as cleared by this protocol.

## 7. Required reports and stop points

After development, report measured results and artifacts, including review rate,
wrong auto-accepts, latency, registry/link/date scenario realized counts, and
Surya terms/status if applicable. Stop if review exceeds 15%, if safeguards or
label isolation fail, or if commercial-use status is represented as verified.
Then freeze and present hashes/commit for review. **Wait for explicit user
approval before generating or running the final set.**

This document defines a protocol only. Until the review is approved, do not
generate a master, transactions, documents, labels, or any final data; do not
change `docs/PROJECT_HANDOFF.md`, existing G7 data, validation, or test-seen.
