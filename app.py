"""Flask web application for invoice extraction and record management."""

import csv
import io
import logging
import os
import secrets
import uuid
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import load_dotenv
import cv2
import numpy as np
from flask import (
    Flask, Response, abort, flash, redirect, render_template, request,
    session, url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from db import (
    DuplicateInvoiceError,
    delete_invoice,
    export_invoices,
    get_dashboard_summary,
    get_invoice,
    list_invoices,
    save_invoice,
)
from src.invoice_parse import extract_invoice_data
from src.ocr_test import assess_image_quality, extract_text

load_dotenv()


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
PAGE_SIZE = 10


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
        UPLOAD_FOLDER=os.getenv("UPLOAD_FOLDER", str(Path(__file__).resolve().parent / "uploads")),
        SECRET_KEY=os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    if test_config:
        app.config.update(test_config)

    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
    logger = logging.getLogger(__name__)

    @app.template_filter("money")
    def money(value):
        try:
            return f"{Decimal(str(value or 0)):,.2f}"
        except (InvalidOperation, TypeError, ValueError):
            return "0.00"

    @app.context_processor
    def inject_csrf_token():
        token = session.get("csrf_token")
        if not token:
            token = secrets.token_urlsafe(32)
            session["csrf_token"] = token
        return {"csrf_token": token}

    def csrf_is_valid():
        supplied = request.form.get("csrf_token", "")
        expected = session.get("csrf_token", "")
        return bool(supplied and expected and secrets.compare_digest(supplied, expected))

    @app.route("/", methods=["GET", "POST"])
    def home():
        if request.method == "GET":
            return render_template("index.html")
        if not csrf_is_valid():
            return render_template("index.html", error="The form expired. Refresh the page and try again."), 400

        uploaded_file = request.files.get("invoice")
        if uploaded_file is None or not uploaded_file.filename:
            return render_template("index.html", error="Choose an invoice image to upload."), 400

        safe_name = secure_filename(uploaded_file.filename)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            return render_template("index.html", error="Unsupported image file type."), 400

        content = uploaded_file.read(MAX_UPLOAD_BYTES + 1)
        if not content:
            return render_template("index.html", error="The uploaded file is empty."), 400
        if len(content) > MAX_UPLOAD_BYTES:
            return render_template("index.html", error="File exceeds the 10 MB upload limit."), 413
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return render_template("index.html", error="The file is not a readable image."), 400

        upload_dir = Path(app.config["UPLOAD_FOLDER"])
        upload_dir.mkdir(parents=True, exist_ok=True)
        file_path = upload_dir / f"{uuid.uuid4().hex}{suffix}"
        file_path.write_bytes(content)

        try:
            quality_warning = assess_image_quality(file_path)
            text = extract_text(
                str(file_path), pipeline=os.getenv("OCR_PIPELINE", "baseline").lower()
            )
            data = extract_invoice_data(text)
            if data["is_valid"]:
                try:
                    save_invoice(data)
                except DuplicateInvoiceError:
                    return render_template(
                        "index.html", data=data, warning=quality_warning,
                        error="An invoice with this invoice number already exists. The duplicate was not saved.",
                    ), 409
                message = "Invoice extracted and saved."
            else:
                message = "Extraction completed. Review the missing or invalid fields; this record was not saved."
            return render_template(
                "index.html", data=data, message=message, warning=quality_warning
            )
        except Exception:
            logger.exception("Invoice processing failed for upload %s", file_path.name)
            return render_template(
                "index.html",
                error="Invoice processing or database save failed. Check the application log for details.",
            ), 500

    @app.get("/dashboard")
    def dashboard():
        try:
            summary = get_dashboard_summary()
            return render_template("dashboard.html", summary=summary)
        except Exception:
            logger.exception("Dashboard request failed")
            return render_template("dashboard.html", error="Could not load dashboard data from the database."), 500

    @app.get("/invoices")
    def invoice_history():
        search = request.args.get("q", "").strip()[:100]
        date_from = request.args.get("date_from", "").strip()
        date_to = request.args.get("date_to", "").strip()
        try:
            page = max(1, int(request.args.get("page", "1")))
        except ValueError:
            return render_template("invoices.html", error="Page must be a positive number.", result=None), 400

        for label, value in (("Start date", date_from), ("End date", date_to)):
            if value:
                try:
                    datetime.strptime(value, "%Y-%m-%d")
                except ValueError:
                    return render_template("invoices.html", error=f"{label} must use YYYY-MM-DD format.", result=None), 400
        if date_from and date_to and date_from > date_to:
            return render_template("invoices.html", error="Start date must not be after end date.", result=None), 400

        try:
            result = list_invoices(
                search=search, date_from=date_from or None, date_to=date_to or None,
                page=page, page_size=PAGE_SIZE,
            )
            return render_template(
                "invoices.html", result=result, search=search,
                date_from=date_from, date_to=date_to,
            )
        except Exception:
            logger.exception("Invoice history request failed")
            return render_template("invoices.html", error="Could not load invoice history.", result=None), 500

    @app.get("/invoices/<int:invoice_id>")
    def invoice_detail(invoice_id):
        try:
            invoice = get_invoice(invoice_id)
        except Exception:
            logger.exception("Invoice detail request failed for id %s", invoice_id)
            return render_template("invoice_detail.html", error="Could not load invoice details."), 500
        if invoice is None:
            abort(404)
        return render_template("invoice_detail.html", invoice=invoice)

    @app.post("/invoices/<int:invoice_id>/delete")
    def invoice_delete(invoice_id):
        if not csrf_is_valid():
            abort(400, description="The form expired. Refresh the page and try again.")
        if request.form.get("confirm_delete") != "yes":
            invoice = get_invoice(invoice_id)
            if invoice is None:
                abort(404)
            return render_template(
                "invoice_detail.html", invoice=invoice,
                error="Confirm deletion by checking the confirmation box.",
            ), 400
        try:
            deleted = delete_invoice(invoice_id)
        except Exception:
            logger.exception("Invoice deletion failed for id %s", invoice_id)
            invoice = get_invoice(invoice_id)
            return render_template(
                "invoice_detail.html", invoice=invoice,
                error="Could not delete this invoice. Check the application log.",
            ), 500
        if not deleted:
            abort(404)
        flash("Invoice deleted.", "success")
        return redirect(url_for("invoice_history"))

    @app.get("/invoices/export.csv")
    def invoice_export():
        try:
            invoices = export_invoices()
        except Exception:
            logger.exception("Invoice CSV export failed")
            abort(500, description="Could not export invoice records.")

        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(("invoice_number", "invoice_date", "vendor_name", "total_amount"))
        for invoice in invoices:
            values = []
            for field in ("invoice_number", "invoice_date", "vendor_name", "total_amount"):
                value = str(invoice.get(field, ""))
                if value[:1] in ("=", "+", "-", "@", "\t", "\r"):
                    value = "'" + value
                values.append(value)
            writer.writerow(values)
        response = Response(output.getvalue().encode("utf-8-sig"), mimetype="text/csv; charset=utf-8")
        response.headers["Content-Disposition"] = "attachment; filename=invoices.csv"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return render_template("index.html", error="File exceeds the 10 MB upload limit."), 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "false").lower() == "true")
