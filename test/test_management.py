import csv
import io
import re
import unittest
from decimal import Decimal
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pymysql

from app import create_app
from db import DuplicateInvoiceError, delete_invoice, get_dashboard_summary, list_invoices, save_invoice


class InvoiceManagementRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app({"TESTING": True, "SECRET_KEY": "test-secret"})
        self.client = self.app.test_client()

    def csrf_token(self, path="/"):
        response = self.client.get(path)
        match = re.search(rb'name="csrf_token" value="([^"]+)"', response.data)
        self.assertIsNotNone(match)
        return match.group(1).decode()

    def test_dashboard_renders_values_from_database_summary(self):
        summary = {
            "invoice_count": 3, "total_value": Decimal("251.50"),
            "average_value": Decimal("83.8333"),
            "recent_invoices": [{
                "id": 7, "invoice_number": "000007", "invoice_date": "2026-06-19",
                "vendor_name": "Vendor Ltd", "total_amount": Decimal("101.50"),
            }],
        }
        with patch("app.get_dashboard_summary", return_value=summary) as dashboard:
            response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Total invoices", response.data)
        self.assertIn(b"251.50", response.data)
        self.assertIn(b"000007", response.data)
        dashboard.assert_called_once_with()

    def test_history_passes_search_and_valid_date_filters(self):
        result = {"invoices": [], "total": 0, "page": 1, "page_size": 10, "total_pages": 1}
        with patch("app.list_invoices", return_value=result) as search:
            response = self.client.get("/invoices?q=Acme&date_from=2026-06-01&date_to=2026-06-30")
        self.assertEqual(response.status_code, 200)
        search.assert_called_once_with(
            search="Acme", date_from="2026-06-01", date_to="2026-06-30", page=1, page_size=10
        )

    def test_invalid_date_filter_does_not_query_database(self):
        with patch("app.list_invoices") as search:
            response = self.client.get("/invoices?date_from=not-a-date")
        self.assertEqual(response.status_code, 400)
        search.assert_not_called()

    def test_detail_displays_record_or_returns_404(self):
        record = {"id": 4, "invoice_number": "000004", "invoice_date": "2026-06-19",
                  "vendor_name": "Vendor", "total_amount": Decimal("10.00")}
        with patch("app.get_invoice", return_value=record):
            response = self.client.get("/invoices/4")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"000004", response.data)
        with patch("app.get_invoice", return_value=None):
            missing = self.client.get("/invoices/404")
        self.assertEqual(missing.status_code, 404)

    def test_delete_requires_csrf_and_explicit_confirmation(self):
        record = {"id": 4, "invoice_number": "000004", "invoice_date": "2026-06-19",
                  "vendor_name": "Vendor", "total_amount": Decimal("10.00")}
        with patch("app.get_invoice", return_value=record), patch("app.delete_invoice") as delete:
            token = self.csrf_token("/invoices/4")
            missing_confirmation = self.client.post(
                "/invoices/4/delete", data={"csrf_token": token}
            )
            no_csrf = self.client.post(
                "/invoices/4/delete", data={"confirm_delete": "yes"}
            )
        self.assertEqual(missing_confirmation.status_code, 400)
        self.assertEqual(no_csrf.status_code, 400)
        delete.assert_not_called()

    def test_confirmed_delete_posts_and_redirects(self):
        record = {"id": 4, "invoice_number": "000004", "invoice_date": "2026-06-19",
                  "vendor_name": "Vendor", "total_amount": Decimal("10.00")}
        with patch("app.get_invoice", return_value=record):
            token = self.csrf_token("/invoices/4")
        with patch("app.delete_invoice", return_value=True) as delete:
            response = self.client.post(
                "/invoices/4/delete",
                data={"csrf_token": token, "confirm_delete": "yes"},
            )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/invoices", response.headers["Location"])
        delete.assert_called_once_with(4)

    def test_csv_export_preserves_leading_zero_invoice_number(self):
        records = [{
            "invoice_number": "000001", "invoice_date": "2030-06-02",
            "vendor_name": "Olivia Wilson", "total_amount": Decimal("755.00"),
        }]
        with patch("app.export_invoices", return_value=records):
            response = self.client.get("/invoices/export.csv")
        self.assertEqual(response.status_code, 200)
        rows = list(csv.reader(io.StringIO(response.data.decode("utf-8-sig"))))
        self.assertEqual(rows[1][0], "000001")
        self.assertEqual(response.mimetype, "text/csv")

    def test_duplicate_upload_shows_clear_message(self):
        token = self.csrf_token()
        ok, image = cv2.imencode(".png", np.full((12, 12, 3), 255, dtype=np.uint8))
        self.assertTrue(ok)
        extracted = {
            "invoice_number": "INV-1", "invoice_date": "2026-06-19",
            "vendor_name": "Vendor", "total_amount": "20.00",
            "errors": {}, "is_valid": True,
        }
        with patch("app.extract_text", return_value="OCR"), \
             patch("app.extract_invoice_data", return_value=extracted), \
             patch("app.save_invoice", side_effect=DuplicateInvoiceError("INV-1")):
            response = self.client.post("/", data={
                "csrf_token": token,
                "invoice": (io.BytesIO(image.tobytes()), "invoice.png"),
            })
        self.assertEqual(response.status_code, 409)
        self.assertIn(b"already exists", response.data)
        self.assertIn(b"duplicate was not saved", response.data)


class InvoiceManagementDatabaseTests(unittest.TestCase):
    def test_dashboard_uses_aggregate_queries_and_recent_ids(self):
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.return_value = {
            "invoice_count": 2, "total_value": Decimal("30.00"),
            "average_value": Decimal("15.00"),
        }
        cursor.fetchall.return_value = [{"id": 2, "invoice_number": "000002"}]
        with patch("db.get_connection", return_value=connection):
            summary = get_dashboard_summary(recent_limit=3)
        statements = [call.args for call in cursor.execute.call_args_list]
        self.assertIn("COUNT(*) AS invoice_count", statements[0][0])
        self.assertIn("SUM(total_amount)", statements[0][0])
        self.assertIn("AVG(total_amount)", statements[0][0])
        self.assertIn("ORDER BY id DESC LIMIT %s", statements[1][0])
        self.assertEqual(statements[1][1], (3,))
        self.assertEqual(summary["invoice_count"], 2)
        self.assertEqual(len(summary["recent_invoices"]), 1)
        connection.close.assert_called_once()

    def test_duplicate_insert_rolls_back_and_raises_domain_error(self):
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.execute.side_effect = pymysql.err.IntegrityError(1062, "duplicate invoice number")
        data = {"invoice_number": "000001", "invoice_date": "2030-06-02",
                "vendor_name": "Vendor", "total_amount": "755.00"}
        with patch("db.get_connection", return_value=connection):
            with self.assertRaises(DuplicateInvoiceError):
                save_invoice(data)
        connection.rollback.assert_called_once()
        connection.close.assert_called_once()

    def test_invoice_search_uses_parameterized_filters_and_pagination(self):
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.return_value = {"total": 21}
        cursor.fetchall.return_value = []
        with patch("db.get_connection", return_value=connection):
            result = list_invoices(
                search="Acme", date_from="2026-06-01", date_to="2026-06-30", page=2, page_size=10
            )
        self.assertEqual(result["total"], 21)
        self.assertEqual(result["page"], 2)
        queries = [call.args for call in cursor.execute.call_args_list]
        self.assertIn("invoice_number LIKE %s OR vendor_name LIKE %s", queries[0][0])
        self.assertIn("STR_TO_DATE(invoice_date", queries[0][0])
        self.assertEqual(queries[0][1][:2], ("%Acme%", "%Acme%"))
        self.assertEqual(queries[1][1][-2:], (10, 10))
        connection.close.assert_called_once()

    def test_delete_only_targets_selected_primary_key(self):
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.rowcount = 1
        with patch("db.get_connection", return_value=connection):
            deleted = delete_invoice(12)
        sql, values = cursor.execute.call_args.args
        self.assertEqual(sql, "DELETE FROM invoices WHERE id = %s")
        self.assertEqual(values, (12,))
        self.assertTrue(deleted)
        connection.commit.assert_called_once()
        connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
