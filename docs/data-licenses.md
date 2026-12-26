# Data and model licence log

Checked October 2026 from the sources named. Update the date when a source is re-checked.

| Source | Licence as stated | Status in AuditMate |
|---|---|---|
| FATURA (Zenodo record 10371464) | CC BY 4.0; attribution required (Limam, Dhiaf, Kessentini) | Not downloaded. Optional English layout check. |
| CORU / ReceiptSense (Hugging Face `abdoelsayed/CORU`) | Conflicting: card body says MIT; HF metadata says CC BY 4.0. Confirm terms per component before redistribution or commercial use. | Local slices used for OCR evaluation and vocabulary. See investigation in `PROJECT_HANDOFF.md`. |
| AMuRD | Non-commercial (CC-BY-NC-ND 4.0 per the paper); access terms vary by host | Not used. |
| Humans in the Loop Arabic Documents OCR (Kaggle) | Not verified | Not used. |
| LayoutLMv3-base weights | CC BY-NC-SA 4.0 on the model card (history of changes) | Candidate only. Non-commercial. Decision at Gate A. |
| Donut base weights | Not verified directly | Confirm at Gate A. |

Rules: raw third-party data stays in `data/` (git-ignored) and is never committed.
Non-receipt and personal-document lines found in CORU's OCR split are excluded and
never redistributed.

## Surya verification, 2026-12-25

The [repository](https://github.com/datalab-to/surya) identifies the code as Apache-2.0;
the [2.5](https://huggingface.co/datalab-to/surya-ocr-2.5) and
[GGUF](https://huggingface.co/datalab-to/surya-ocr-2.5-gguf) cards identify OpenRAIL
weights. The [model licence](https://github.com/datalab-to/surya/blob/master/MODEL_LICENSE)
contains additional restrictions. Personal/research use is excepted from the
$5M prior-year gross revenue and total funding restrictions; competing products
or services are separately restricted. Broader commercial licensing may be
available from Datalab. Section 7 requires credit, original model link, licence
copy and identification of changes, including in connection with outputs;
redistribution also requires retaining notices and passing on use restrictions.
Commercial eligibility and competition status for AuditMate are unverified.
The code licence does not grant unrestricted rights to the weights.
