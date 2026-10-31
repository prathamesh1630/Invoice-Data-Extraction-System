# Invoice Data Extraction System

A local Flask application that turns invoice images into structured records. It uses Tesseract OCR and regular expressions to extract invoice number, date, vendor, and total, validates those values, and stores valid records in the existing MySQL database.

## Problem and features

Manual invoice entry is repetitive and error-prone. This project demonstrates an understandable OCR-to-database workflow with a human review step for incomplete extraction.

- Upload common invoice image formats with a 10 MB limit and image-content validation.
- Select the original baseline, existing improved, or new robust OCR pipeline.
- Extract and validate four invoice fields; incomplete records are shown for review and are not saved.
- Reject duplicate invoice numbers using the table's existing unique constraint.
- View a dashboard, searchable and date-filtered paginated invoice history, and individual invoice details.
- Delete an individual record only through a CSRF-protected POST form with explicit confirmation.
- Export records to CSV, preserving invoice numbers such as `000001` as text and escaping spreadsheet formula prefixes.
- Compare OCR output against manually verified labels using a reproducible evaluation tool.

## Technology

Python, Flask, PyMySQL, MySQL, OpenCV, Tesseract OCR, pytesseract, NumPy, Pillow, regular expressions, HTML, and CSS. Python package requirements are in `requirements.txt`; Tesseract itself is a separate Windows application.

## Architecture and project structure

The request flow is `app.py` (routes, upload validation, presentation) → `src/ocr_test.py` (image preprocessing and Tesseract) → `src/invoice_parse.py` (regex extraction and field validation) → `db.py` (parameterized MySQL operations). Jinja templates render upload, dashboard, history, and detail screens. The evaluation module runs the OCR pipelines against image files and the manually labeled CSV independently of the web app.

```text
app.py                         Flask routes and upload validation
db.py                          MySQL connection and invoice queries
src/
  invoice_parse.py             Extraction and validation
  ocr_test.py                  Baseline, improved and robust OCR pipelines
  evaluate_ocr.py              Labeled pipeline evaluation/reporting
templates/                     Flask/Jinja pages
static/                        Optional static assets (currently empty)
data/
  sample_data/                 Evaluation invoice images
  evaluation/labels.csv        Manually verified expected values
reports/ocr_comparison.md      Last measured OCR comparison
test/                          Automated unit and route tests
test_db.py                     Opt-in read-only MySQL smoke test
uploads/                       Runtime uploaded images (ignored by Git)
requirements.txt               Direct Python dependencies
```

## Windows setup

Run these commands from the project root in PowerShell. Python 3.10 or later is recommended.

```powershell
py -3 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the interpreter directly as shown in the commands below, or use `venv\Scripts\activate.bat` from Command Prompt.

### Install and configure Tesseract

Install the Windows Tesseract OCR executable separately (for example, the UB Mannheim Windows build). Ensure `tesseract.exe` is on `PATH`. If the application cannot locate it, configure `pytesseract.pytesseract.tesseract_cmd` in `src/ocr_test.py` for your local installation. Verify with:

```powershell
tesseract --version
```

The Python package `pytesseract` is only a wrapper; it does not install the Tesseract executable.

### MySQL configuration

Start MySQL and configure the existing `invoice_db` database and `invoices` table. The application expects the table supplied for this project, with columns `id`, `invoice_number`, `invoice_date`, `vendor_name`, and `total_amount`; `invoice_number` must retain its existing unique constraint. This project does not run migrations or create, drop, truncate, or alter tables.

Copy `.env.example` to `.env` in the project root and replace the placeholders with your local settings. `python-dotenv` loads `.env` automatically when `app.py` or `db.py` is imported. The file is ignored by Git; never commit credentials or secret keys. The same variables may instead be set in the process environment:

```powershell
$env:DB_HOST = "127.0.0.1"
$env:DB_PORT = "3306"
$env:DB_USER = "your_mysql_user"
$env:DB_PASSWORD = "your_mysql_password"
$env:DB_NAME = "invoice_db"
```

`DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, and `DB_NAME` are required by `db.py`. An empty password is allowed for local MySQL configurations, but the variable must be present. Missing settings and invalid ports produce clear configuration errors without printing credential values. `FLASK_SECRET_KEY` is read by Flask and falls back to a per-process random key if omitted; set a stable private value for normal use. `FLASK_DEBUG` defaults to false. `OCR_PIPELINE` defaults to `baseline`; set it to `improved` to use the experimental OCR path. `UPLOAD_FOLDER` and `LOG_LEVEL` are optional.

The schema documented above is based on the project owner-provided DDL. Live read-only schema verification was unavailable in the review environment because MySQL rejected the configured `root@localhost` connection (access denied). No live database rows were changed.

## Run the application

With the virtual environment active and MySQL/Tesseract configured:

```powershell
python app.py
```

Open `http://127.0.0.1:5000`. Keep `FLASK_DEBUG` unset or false outside local development. The upload page reports missing/invalid fields; only valid records are inserted. Use **Invoices** to search by invoice number or vendor, filter by date, navigate pages, inspect a record, or export the CSV. Delete is available on an invoice detail page and requires explicit confirmation. Deleting a database record does not delete its uploaded image; upload files are retained in the configured upload directory.

## OCR pipeline selection

The default `baseline` path preserves the original 2x resize, grayscale, Gaussian blur, adaptive threshold, morphological opening, and Tesseract PSM 6 behavior. Set `OCR_PIPELINE=improved` to use the existing contrast-enhanced alternative. Set `OCR_PIPELINE=robust` to add conservative document-boundary/perspective correction, small-angle deskew, upscaling for small images, denoising, CLAHE/sharpening, two threshold variants and PSM 4/6/11. The robust candidate selection uses Tesseract mean token confidence only as a heuristic, not proof of correctness; it may run up to six OCR passes and take longer. The app displays a warning when an image is small, blurry, or low contrast. No preprocessing can recover text that is not visibly captured in the source image. The baseline remains the default.

## Evaluation and measured results

`data/evaluation/labels.csv` contains manually verified labels for the two images in `data/sample_data/`. These expected values are not generated by OCR. To add data, use the documented CSV header and manually verify every expected field from each original image; keep invoice numbers as strings and dates in `YYYY-MM-DD` format. See [data/evaluation/README.md](data/evaluation/README.md).

Run the comparison from the repository root:

```powershell
python -m src.evaluate_ocr
```

The tool reports exact normalized field matches, per-field and overall accuracy, missing values, full-record successes/failures, and average measured OCR time per image. The checked-in report is the actual recorded run on **2 labeled images**:

| Pipeline | Field accuracy | Correct fields | Fully correct invoices | Failed invoices | Average OCR time per invoice |
|---|---:|---:|---:|---:|---:|
| Baseline | 50.00% | 4/8 | 0/2 | 2/2 | 1.2789 s |
| Improved | 100.00% | 8/8 | 2/2 | 0/2 | 5.0456 s |
| Robust | 75.00% | 6/8 | 0/2 | 2/2 | 7.5103 s |

Field-level accuracy (correct / labeled):

| Pipeline | Invoice number | Invoice date | Vendor name | Total amount |
|---|---:|---:|---:|---:|
| Baseline | 1/2 (50%) | 0/2 (0%) | 1/2 (50%) | 2/2 (100%) |
| Improved | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) | 2/2 (100%) |
| Robust | 1/2 (50%) | 2/2 (100%) | 1/2 (50%) | 2/2 (100%) |

These figures describe one run on only these two images, not expected accuracy on other invoices. On this small dataset, the new robust pipeline scored below the existing improved pipeline and took longer; it should be treated as experimental, not as a demonstrated accuracy improvement. Add a larger, varied, manually verified sample before drawing broader conclusions. See [reports/ocr_comparison.md](reports/ocr_comparison.md) for missing-field counts and pipeline details.

## Tests

Run the automated suite:

```powershell
python -m unittest discover -s test -v
python -m unittest test_db -v
```

The unit and Flask route tests use mocked database access and do not change live data. The optional MySQL smoke test is skipped unless explicitly enabled. For a live read-only connection check, set the environment variables above and run:

```powershell
$env:RUN_DB_INTEGRATION = "1"
python -m unittest test_db -v
```

This smoke test executes only `SELECT 1`; it does not verify the table schema or modify records. To run compile and whitespace checks:

```powershell
python -m compileall -q app.py db.py src test test_db.py
git diff --check
```

## Screenshots

No screenshots are currently included. Add reviewed screenshots of the dashboard, invoice history, upload result, and invoice details here when available. Avoid including credentials or sensitive invoice data.

## Current limitations and future work

- OCR accuracy evaluation has only two labeled images; layouts and scan quality need broader coverage.
- Live MySQL schema and CRUD verification depends on credentials and a running server; automated DB operation tests currently use mocks.
- Invoice dates remain stored in the existing `VARCHAR(20)` field; changing the schema would require separate approval and migration planning.
- Uploaded image files are retained when a record is deleted; add a retention policy before production use.
- Potential next steps include larger labeled evaluations, confidence-based human review, file retention controls, authentication/authorization, and production deployment hardening.
