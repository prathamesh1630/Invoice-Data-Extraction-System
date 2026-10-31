import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.evaluate_ocr import evaluate_pipeline, load_labels, render_report
from src.ocr_test import (
    _correct_document_perspective,
    _deskew_image,
    _robust_variants,
    assess_image_quality,
    extract_text,
    preprocess_image,
)


class EvaluationTests(unittest.TestCase):
    def test_ground_truth_keeps_leading_zero_invoice_number(self):
        rows = load_labels("data/evaluation/labels.csv")
        self.assertEqual(rows[0]["invoice_number"], "000001")
        self.assertEqual(rows[0]["invoice_date"], "2030-06-02")
        self.assertEqual(rows[0]["total_amount"], "755.00")

    def test_loads_manually_labeled_csv_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            labels_path = Path(directory) / "labels.csv"
            with labels_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=(
                    "image", "invoice_number", "invoice_date", "vendor_name", "total_amount"
                ))
                writer.writeheader()
                writer.writerow({
                    "image": "invoice.png", "invoice_number": "INV-1",
                    "invoice_date": "2026-06-19", "vendor_name": "Vendor Ltd",
                    "total_amount": "125.00",
                })
            rows = load_labels(labels_path)
        self.assertEqual(rows[0]["invoice_number"], "INV-1")
        self.assertEqual(rows[0]["total_amount"], "125.00")

    def test_missing_fields_count_as_incorrect_and_are_tracked(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "invoice.png"
            image_path.write_bytes(b"test fixture")
            expected = {
                "image": "invoice.png", "invoice_number": "INV-1",
                "invoice_date": "2026-06-19", "vendor_name": "Vendor Ltd",
                "total_amount": "125.00",
            }
            extracted = {
                "invoice_number": None, "invoice_date": "2026-06-19",
                "vendor_name": "vendor ltd", "total_amount": "125.00",
            }
            with patch("src.evaluate_ocr.extract_text", return_value="OCR"), \
                 patch("src.evaluate_ocr.extract_invoice_data", return_value=extracted):
                result = evaluate_pipeline([expected], directory, "baseline")

        self.assertEqual(result["fields"]["invoice_number"]["missing_extractions"], 1)
        self.assertEqual(result["fields"]["invoice_number"]["accuracy"], 0)
        self.assertEqual(result["overall"]["accuracy"], 0.75)
        self.assertEqual(result["successful_extractions"], 0)
        self.assertEqual(result["failed_extractions"], 1)
        self.assertGreaterEqual(result["average_ocr_seconds"], 0)

    def test_unlabeled_rows_do_not_produce_accuracy_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "invoice.png").write_bytes(b"test fixture")
            row = {"image": "invoice.png", "invoice_number": "", "invoice_date": "",
                   "vendor_name": "", "total_amount": ""}
            with patch("src.evaluate_ocr.extract_text", return_value="OCR"), \
                 patch("src.evaluate_ocr.extract_invoice_data", return_value={}):
                result = evaluate_pipeline([row], directory, "improved")
        self.assertIsNone(result["overall"]["accuracy"])
        self.assertIsNone(result["successful_extractions"])
        self.assertIsNotNone(result["average_ocr_seconds"])
        self.assertEqual(result["fields"]["invoice_number"]["expected_absent"], 0)

    def test_report_marks_accuracy_unavailable_without_labels(self):
        blank_summary = {
            "pipeline": "baseline", "invoice_count": 0, "average_ocr_seconds": 0.1,
            "fields": {field: {"labeled": 0, "correct": 0, "incorrect": 0,
                               "missing_extractions": 0, "expected_absent": 0, "accuracy": None}
                       for field in ("invoice_number", "invoice_date", "vendor_name", "total_amount")},
            "overall": {"labeled_fields": 0, "correct_fields": 0, "accuracy": None},
            "successful_extractions": None, "failed_extractions": None,
        }
        report = render_report(
            {"baseline": blank_summary, "improved": blank_summary, "robust": blank_summary},
            "labels.csv",
        )
        self.assertIn("No manually labeled expected values", report)
        self.assertIn("N/A", report)


class OCRPipelineTests(unittest.TestCase):
    def test_baseline_path_keeps_psm_6_call(self):
        with patch("src.ocr_test.preprocess_image", return_value="processed") as preprocess, \
             patch("src.ocr_test.pytesseract.image_to_string", return_value="baseline text") as ocr:
            text = extract_text("invoice.png", pipeline="baseline")
        self.assertEqual(text, "baseline text")
        preprocess.assert_called_once_with("invoice.png", pipeline="baseline")
        ocr.assert_called_once_with("processed", config="--psm 6")

    def test_improved_path_selects_highest_confidence_candidate(self):
        images = (np.zeros((20, 20), dtype=np.uint8), np.ones((20, 20), dtype=np.uint8))
        with patch("src.ocr_test._improved_variants", return_value=images), \
             patch("src.ocr_test._read_ocr_candidate", side_effect=[
                 ("low", 30), ("medium", 70), ("best", 90), ("last", 50)
             ]) as read_candidate:
            text = extract_text("invoice.png", pipeline="improved")
        self.assertEqual(text, "best")
        self.assertEqual(read_candidate.call_count, 4)

    def test_improved_preprocessing_accepts_a_small_readable_image(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small.png"
            import cv2
            image = np.full((24, 32, 3), 255, dtype=np.uint8)
            cv2.putText(image, "INVOICE", (1, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            self.assertTrue(cv2.imwrite(str(path), image))
            processed = preprocess_image(path, pipeline="improved")
        self.assertEqual(processed.ndim, 2)
        self.assertEqual(set(np.unique(processed)).issubset({0, 255}), True)

    def test_robust_path_compares_page_modes_and_uses_confidence_heuristic(self):
        images = (np.zeros((40, 60), dtype=np.uint8), np.ones((40, 60), dtype=np.uint8))
        responses = [(f"candidate-{index}", confidence) for index, confidence in enumerate(
            (15, 20, 30, 40, 90, 50)
        )]
        with patch("src.ocr_test.cv2.imread", return_value=np.zeros((20, 30, 3), dtype=np.uint8)), \
             patch("src.ocr_test._robust_variants", return_value=images), \
             patch("src.ocr_test._read_ocr_candidate", side_effect=responses) as reader:
            text = extract_text("invoice.png", pipeline="robust")

        self.assertEqual(text, "candidate-4")
        self.assertEqual(reader.call_count, 6)
        self.assertEqual(
            [call.args[1] for call in reader.call_args_list],
            ["--oem 3 --psm 4", "--oem 3 --psm 6", "--oem 3 --psm 11"] * 2,
        )

    def test_robust_preprocessing_upscales_and_returns_threshold_variants(self):
        image = np.full((230, 345, 3), 255, dtype=np.uint8)
        import cv2
        cv2.putText(image, "INVOICE", (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        variants = _robust_variants(image)
        self.assertEqual(len(variants), 2)
        self.assertGreater(variants[0].shape[0], image.shape[0])
        self.assertEqual(variants[0].shape, variants[1].shape)
        self.assertTrue(set(np.unique(variants[0])).issubset({0, 255}))

    def test_document_boundary_warps_a_clear_quadrilateral(self):
        import cv2
        image = np.zeros((400, 500, 3), dtype=np.uint8)
        page = np.array([[90, 30], [420, 60], [390, 370], [60, 330]], dtype=np.int32)
        cv2.fillConvexPoly(image, page, (245, 245, 245))
        corrected = _correct_document_perspective(image)
        self.assertNotEqual(corrected.shape[:2], image.shape[:2])
        self.assertGreater(min(corrected.shape[:2]), 250)

    def test_deskew_returns_a_valid_image_and_quality_check_warns_on_small_blurry_scan(self):
        import cv2
        image = np.full((230, 345, 3), 255, dtype=np.uint8)
        cv2.putText(image, "INVOICE", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        deskewed = _deskew_image(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        self.assertEqual(deskewed.shape, image.shape[:2])

        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "low_quality.png"
            self.assertTrue(cv2.imwrite(str(image_path), np.full_like(image, 245)))
            warning = assess_image_quality(image_path)
        self.assertIn("Image quality warning", warning)
        self.assertIn("small", warning)


if __name__ == "__main__":
    unittest.main()
