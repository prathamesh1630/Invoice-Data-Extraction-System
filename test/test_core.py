import io
import re
import tempfile
import unittest
from unittest.mock import patch

from app import create_app
from db import save_invoice
from src.invoice_parse import extract_invoice_data, validate_invoice_data


class ExtractionTests(unittest.TestCase):
    def test_extracts_and_normalizes_common_fields(self):
        result = extract_invoice_data(
            "Acme Solutions Ltd\nInvoice Number: INV-42\nInvoice Date: 19/06/2026\n"
            "Grand Total: $12,095.00"
        )
        self.assertEqual(result["invoice_number"], "INV-42")
        self.assertEqual(result["invoice_date"], "2026-06-19")
        self.assertEqual(result["vendor_name"], "Acme Solutions Ltd")
        self.assertEqual(result["total_amount"], "12095.00")
        self.assertTrue(result["is_valid"])
        self.assertEqual(result["errors"], {})

    def test_missing_and_invalid_fields_are_reported(self):
        result = validate_invoice_data({
            "invoice_number": None,
            "invoice_date": "2026-02-31",
            "vendor_name": "Vendor",
            "total_amount": "not money",
        })
        self.assertFalse(result["is_valid"])
        self.assertEqual(set(result["errors"]), {"invoice_number", "invoice_date", "total_amount"})

    def test_sparse_layout_sender_and_text_date(self):
        result = extract_invoice_data(
            "YOUR LOGO\nYOUR NO. 000001\nINVOICE\nDate: 02 June, 2030\n"
            "Billed to: From:\nStudio Showde\nOlivia Wilson\nTotal\n$755"
        )
        self.assertEqual(result["invoice_number"], "000001")
        self.assertEqual(result["invoice_date"], "2030-06-02")
        self.assertEqual(result["vendor_name"], "Olivia Wilson")
        self.assertEqual(result["total_amount"], "755.00")

    def test_dense_invoice_prefers_total_amount_over_subtotal(self):
        result = extract_invoice_data(
            "ABC Technologies Pvt Ltd\nInvoice Number __:_ INV-2026-001\n"
            "invoice Date � 19/06/2026\nSub Total 10,250.00\n"
            "TOTAL AMOUNT 12,095.00"
        )
        self.assertEqual(result["invoice_number"], "INV-2026-001")
        self.assertEqual(result["invoice_date"], "2026-06-19")
        self.assertEqual(result["vendor_name"], "ABC Technologies Pvt Ltd")
        self.assertEqual(result["total_amount"], "12095.00")

    def test_invoice_no_label_is_not_mistaken_for_vendor(self):
        result = extract_invoice_data(
            "Invoice No:\nINV-2026-004\n"
            "Date:\n14/10/2026\nINVOICE\n"
            "Bill To:\nMichael & Mary Smith\n"
            "123 River View Rd, Spring Town, County, 45678\n"
            "No\nItem Description\nPrice\nQuantity\nAmount\n"
            "Laptop (15-inch, Intel i5, 8 GB RAM,\n57,999\n1\n57,999\n"
            "Total Amount\n%88,082\n"
            "TechMart Solutions\n"
            "456 Industrial Area, Bangalore, 560076\n"
            "support@techmart.com | +91 98765 43210"
        )
        self.assertEqual(result["invoice_number"], "INV-2026-004")
        self.assertEqual(result["invoice_date"], "2026-10-14")
        self.assertEqual(result["vendor_name"], "TechMart Solutions")
        self.assertEqual(result["total_amount"], "88082.00")
        self.assertTrue(result["is_valid"])


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.app = create_app({"TESTING": True, "SECRET_KEY": "test-secret", "UPLOAD_FOLDER": self.temp_dir, "MAX_CONTENT_LENGTH": 1024})
        self.client = self.app.test_client()

    def csrf_token(self):
        response = self.client.get("/")
        match = re.search(rb'name="csrf_token" value="([^"]+)"', response.data)
        self.assertIsNotNone(match)
        return match.group(1).decode()

    def test_missing_and_disallowed_uploads_are_rejected(self):
        token = self.csrf_token()
        self.assertEqual(self.client.post("/", data={"csrf_token": token}).status_code, 400)
        response = self.client.post("/", data={"csrf_token": token, "invoice": (io.BytesIO(b"bad"), "malware.exe")})
        self.assertEqual(response.status_code, 400)

    def test_non_image_with_image_extension_is_rejected(self):
        response = self.client.post("/", data={"csrf_token": self.csrf_token(), "invoice": (io.BytesIO(b"not an image"), "invoice.png")})
        self.assertEqual(response.status_code, 400)

    def test_upload_over_configured_size_limit_returns_413(self):
        response = self.client.post(
            "/",
            data={
                "csrf_token": self.csrf_token(),
                "invoice": (io.BytesIO(b"x" * 2048), "invoice.png"),
            },
        )
        self.assertEqual(response.status_code, 413)
        self.assertIn(b"10 MB upload limit", response.data)

    def test_valid_image_is_processed_and_saved_with_random_name(self):
        import cv2
        import numpy as np
        ok, encoded = cv2.imencode(".png", np.full((12, 12, 3), 255, dtype=np.uint8))
        self.assertTrue(ok)
        extracted = {
            "invoice_number": "A-1", "invoice_date": "2026-06-19",
            "vendor_name": "Vendor", "total_amount": "20.00", "errors": {}, "is_valid": True,
        }
        with patch("app.extract_text", return_value="ocr text"), patch("app.extract_invoice_data", return_value=extracted), patch("app.save_invoice") as save:
            response = self.client.post("/", data={"csrf_token": self.csrf_token(), "invoice": (io.BytesIO(encoded.tobytes()), "../../invoice.png")})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Invoice extracted and saved", response.data)
        self.assertIn(b"Image quality warning", response.data)
        save.assert_called_once_with(extracted)


class DatabaseTests(unittest.TestCase):
    def test_missing_fields_are_rejected_before_connecting(self):
        with patch("db.get_connection") as connect:
            with self.assertRaises(ValueError):
                save_invoice({"invoice_number": "A-1"})
        connect.assert_not_called()

    def test_database_failure_is_rolled_back_closed_and_propagated(self):
        connection = unittest.mock.MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.execute.side_effect = RuntimeError("insert failed")
        with patch("db.get_connection", return_value=connection):
            with self.assertRaisesRegex(RuntimeError, "insert failed"):
                save_invoice({"invoice_number": "A-1", "invoice_date": "2026-06-19", "vendor_name": "Vendor", "total_amount": "20.00"})
        connection.rollback.assert_called_once()
        connection.close.assert_called_once()

    def test_database_success_uses_existing_columns_and_commits(self):
        connection = unittest.mock.MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        data = {
            "invoice_number": "A-1", "invoice_date": "2026-06-19",
            "vendor_name": "Vendor", "total_amount": "20.00",
        }
        with patch("db.get_connection", return_value=connection):
            save_invoice(data)
        sql, values = cursor.execute.call_args.args
        self.assertIn("(invoice_number, invoice_date, vendor_name, total_amount)", sql)
        self.assertEqual(values, ("A-1", "2026-06-19", "Vendor", "20.00"))
        connection.commit.assert_called_once()
        connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
