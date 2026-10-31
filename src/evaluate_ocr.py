"""Compare OCR pipelines using manually labeled invoices and report timings."""

import argparse
import csv
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

from src.invoice_parse import FIELDS, extract_invoice_data
from src.ocr_test import extract_text


PIPELINES = ("baseline", "improved", "robust")


def load_labels(csv_path):
    """Read a CSV containing manually verified expected values."""
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        has_filename = reader.fieldnames and (
            "filename" in reader.fieldnames or "image" in reader.fieldnames
        )
        if not has_filename or not set(FIELDS).issubset(reader.fieldnames):
            raise ValueError("Label CSV must include filename (or image)," + ",".join(FIELDS))
        rows = []
        for line_number, row in enumerate(reader, start=2):
            image = (row.get("filename") or row.get("image") or "").strip()
            if not image:
                raise ValueError(f"Missing image filename on CSV line {line_number}.")
            expected = {field: (row.get(field) or "").strip() for field in FIELDS}
            if not any(expected.values()):
                raise ValueError(f"CSV line {line_number} has no expected field values.")
            rows.append({"image": image, **expected})
        return rows


def _normalise(field, value):
    value = re.sub(r"\s+", " ", str(value or "")).strip().casefold()
    if field == "total_amount" and value:
        cleaned = re.sub(r"[$\u20ac\u00a3\u20b9,\s]", "", value)
        try:
            return format(Decimal(cleaned).quantize(Decimal("0.01")), ".2f")
        except (InvalidOperation, ValueError):
            pass
    return value


def evaluate_pipeline(rows, images_dir, pipeline):
    """Run one OCR pipeline, score labeled fields, and measure OCR time."""
    field_results = {
        field: {"labeled": 0, "correct": 0, "incorrect": 0,
                "missing_extractions": 0, "expected_absent": 0}
        for field in FIELDS
    }
    invoice_results = []
    elapsed_values = []

    for row in rows:
        image_path = (Path(images_dir) / row["image"]).resolve()
        root = Path(images_dir).resolve()
        if root not in image_path.parents:
            raise ValueError(f"Image path must remain inside the images directory: {row['image']}")
        if not image_path.is_file():
            raise FileNotFoundError(f"Evaluation image does not exist: {image_path}")

        started = time.perf_counter()
        text = extract_text(str(image_path), pipeline=pipeline)
        elapsed = time.perf_counter() - started
        elapsed_values.append(elapsed)
        extracted = extract_invoice_data(text)

        considered = 0
        correct_count = 0
        labels_available = row.get(
            "_labels_available",
            any(str(row.get(field, "") or "").strip() for field in FIELDS),
        )
        for field in FIELDS:
            expected = row.get(field, "")
            actual = extracted.get(field)
            stats = field_results[field]
            if not labels_available:
                continue
            if not str(expected or "").strip():
                stats["expected_absent"] += 1
                continue
            considered += 1
            stats["labeled"] += 1
            if not str(actual or "").strip():
                stats["missing_extractions"] += 1
                stats["incorrect"] += 1
            elif _normalise(field, actual) == _normalise(field, expected):
                stats["correct"] += 1
                correct_count += 1
            else:
                stats["incorrect"] += 1

        invoice_results.append({
            "image": row["image"],
            "ocr_seconds": elapsed,
            "fields_scored": considered,
            "all_labeled_fields_correct": considered > 0 and correct_count == considered,
        })

    for stats in field_results.values():
        stats["accuracy"] = stats["correct"] / stats["labeled"] if stats["labeled"] else None

    total_labeled = sum(item["labeled"] for item in field_results.values())
    total_correct = sum(item["correct"] for item in field_results.values())
    successful = sum(item["all_labeled_fields_correct"] for item in invoice_results)
    labeled_invoice_count = sum(item["fields_scored"] > 0 for item in invoice_results)
    return {
        "pipeline": pipeline,
        "invoice_count": len(rows),
        "average_ocr_seconds": sum(elapsed_values) / len(elapsed_values) if elapsed_values else None,
        "fields": field_results,
        "overall": {
            "labeled_fields": total_labeled,
            "correct_fields": total_correct,
            "accuracy": total_correct / total_labeled if total_labeled else None,
        },
        "successful_extractions": successful if labeled_invoice_count else None,
        "failed_extractions": labeled_invoice_count - successful if labeled_invoice_count else None,
        "labeled_invoices": labeled_invoice_count,
        "invoices": invoice_results,
    }


def evaluate_comparison(rows, images_dir):
    return {pipeline: evaluate_pipeline(rows, images_dir, pipeline) for pipeline in PIPELINES}


def render_report(comparison, dataset_path):
    """Render a concise report; unavailable accuracy is shown as N/A."""
    total = max((result["invoice_count"] for result in comparison.values()), default=0)
    lines = [
        "# OCR Pipeline Evaluation",
        "",
        f"Label source: `{dataset_path}`",
        f"Images processed per pipeline: {total}",
        "",
        "Accuracy uses only non-empty expected values from manually labeled rows. "
        "A missing extraction counts as incorrect; blank fields in a labeled row are treated "
        "as genuinely absent and excluded.",
        "",
        "## Comparison",
        "",
        "| Pipeline | Average OCR seconds per invoice | Overall field accuracy | Correct fields / labeled fields | Fully correct invoices | Failed invoices |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pipeline in PIPELINES:
        result = comparison[pipeline]
        average = result["average_ocr_seconds"]
        accuracy = result["overall"]["accuracy"]
        successful = result["successful_extractions"]
        failed = result["failed_extractions"]
        average_text = f"{average:.4f}" if average is not None else "N/A"
        accuracy_text = f"{accuracy:.2%}" if accuracy is not None else "N/A"
        correct_text = (
            f"{result['overall']['correct_fields']} / {result['overall']['labeled_fields']}"
            if result["overall"]["labeled_fields"] else "N/A"
        )
        success_text = str(successful) if successful is not None else "N/A"
        failure_text = str(failed) if failed is not None else "N/A"
        lines.append(
            f"| {pipeline} | {average_text} | {accuracy_text} | {correct_text} "
            f"| {success_text} | {failure_text} |"
        )

    lines.extend([
        "",
        "## Field results",
        "",
        "| Pipeline | Field | Accuracy | Correct / labeled | Incorrect | Missing extraction | Expected absent |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for pipeline in PIPELINES:
        for field in FIELDS:
            stats = comparison[pipeline]["fields"][field]
            accuracy = f"{stats['accuracy']:.2%}" if stats["accuracy"] is not None else "N/A"
            lines.append(
                f"| {pipeline} | {field} | {accuracy} | {stats['correct']} / {stats['labeled']}"
                f" | {stats['incorrect']} | {stats['missing_extractions']} | {stats['expected_absent']} |"
            )

    if not any(result["overall"]["labeled_fields"] for result in comparison.values()):
        lines.extend([
            "",
            "No manually labeled expected values were provided. Accuracy, successful extractions, "
            "and failed extractions are therefore unavailable. Timing below is measured only on "
            "the listed real image files (one run per image) and is not an accuracy result.",
        ])
    lines.extend([
        "",
        "## Pipeline notes",
        "",
        "- `baseline` retains the original 2x resize, grayscale, Gaussian blur, adaptive threshold, "
        "morphological opening, and Tesseract PSM 6 path.",
        "- `improved` uses CLAHE contrast enhancement, sharpening, adaptive and Otsu threshold "
        "variants, and Tesseract PSM 6/11. It selects the candidate with the highest mean token "
        "confidence. This costs up to four OCR passes per invoice; confidence is a heuristic and "
        "must be judged against labeled accuracy.",
        "- `robust` attempts conservative four-corner document detection and perspective correction, "
        "deskews when near-horizontal lines indicate a small rotation, upscales small images, applies "
        "denoising, CLAHE and sharpening, then tries adaptive/Otsu variants with PSM 4/6/11. It can "
        "cost up to six OCR passes; confidence remains a selection heuristic, not proof of correctness.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="data/evaluation/labels.csv")
    parser.add_argument("--images-dir", default="data/sample_data")
    parser.add_argument("--report", default="reports/ocr_comparison.md")
    args = parser.parse_args()

    rows = load_labels(args.labels)
    if not rows:
        supported = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
        rows = [{"image": path.name, **{field: "" for field in FIELDS}}
                for path in sorted(Path(args.images_dir).iterdir())
                if path.is_file() and path.suffix.lower() in supported]
        for row in rows:
            row["_labels_available"] = False
    comparison = evaluate_comparison(rows, args.images_dir)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(comparison, args.labels), encoding="utf-8")
    print(f"Wrote OCR comparison report: {report_path}")
    print(render_report(comparison, args.labels))


if __name__ == "__main__":
    main()
