# Labeled OCR evaluation data

`labels.csv` contains manually verified expected values for the two images currently in `data/sample_data/`. Expected values were provided by the project owner; they must never be copied from OCR output. Invoice numbers are strings (including leading zeros), dates use `YYYY-MM-DD`, and amounts are decimal values.

Required CSV header:

```csv
filename,invoice_number,invoice_date,vendor_name,total_amount
```

Add one row per labeled image and confirm every expected value against the original image. A blank expected field means that field is genuinely absent and is excluded from its accuracy denominator. Do not leave a value blank only because it is difficult to read. Keep source images unchanged in `data/sample_data/` or pass another directory with the evaluator's `--images-dir` option.

Run the comparison from the repository root:

```powershell
python -m src.evaluate_ocr
```

This writes `reports/ocr_comparison.md`. Accuracy and full-record success/failure counts are based on the manually labeled rows. OCR processing time is measured during each run and depends on the machine and Tesseract installation. The current report covers only two images and is not a representative accuracy guarantee.
