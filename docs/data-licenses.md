# Data and model licence log

Checked October 2026 from the sources named. Update the date when a source is re-checked.

| Source | Licence as stated | Status in AuditMate |
|---|---|---|
| FATURA (Zenodo record 10371464) | CC BY 4.0; attribution required (Limam, Dhiaf, Kessentini) | Not downloaded. Optional English layout check. |
| CORU / ReceiptSense (Hugging Face `abdoelsayed/CORU`) | MIT, per the dataset card | Downloaded: `Receipt/labels.txt`, `Receipt/test.json`, `IE/test.csv`, `OCR/test.zip` (about 44 MB, local only). Used for real Arabic evaluation and as a vocabulary source. Not used for training. |
| AMuRD | Non-commercial (CC-BY-NC-ND 4.0 per the paper); access terms vary by host | Not used. |
| Humans in the Loop Arabic Documents OCR (Kaggle) | Not verified | Not used. |
| LayoutLMv3-base weights | CC BY-NC-SA 4.0 on the model card (history of changes) | Candidate only. Non-commercial. Decision at Gate A. |
| Donut base weights | Not verified directly | Confirm at Gate A. |

Rules: raw third-party data stays in `data/` (git-ignored) and is never committed.
Non-receipt and personal-document lines found in CORU's OCR split are excluded and
never redistributed.