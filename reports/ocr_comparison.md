# OCR Pipeline Evaluation

Label source: `data/evaluation/labels.csv`
Images processed per pipeline: 2

Accuracy uses only non-empty expected values from manually labeled rows. A missing extraction counts as incorrect; blank fields in a labeled row are treated as genuinely absent and excluded.

## Comparison

| Pipeline | Average OCR seconds per invoice | Overall field accuracy | Correct fields / labeled fields | Fully correct invoices | Failed invoices |
|---|---:|---:|---:|---:|---:|
| baseline | 1.2789 | 50.00% | 4 / 8 | 0 | 2 |
| improved | 5.0456 | 100.00% | 8 / 8 | 2 | 0 |
| robust | 7.5103 | 75.00% | 6 / 8 | 0 | 2 |

## Field results

| Pipeline | Field | Accuracy | Correct / labeled | Incorrect | Missing extraction | Expected absent |
|---|---|---:|---:|---:|---:|---:|
| baseline | invoice_number | 50.00% | 1 / 2 | 1 | 1 | 0 |
| baseline | invoice_date | 0.00% | 0 / 2 | 2 | 1 | 0 |
| baseline | vendor_name | 50.00% | 1 / 2 | 1 | 0 | 0 |
| baseline | total_amount | 100.00% | 2 / 2 | 0 | 0 | 0 |
| improved | invoice_number | 100.00% | 2 / 2 | 0 | 0 | 0 |
| improved | invoice_date | 100.00% | 2 / 2 | 0 | 0 | 0 |
| improved | vendor_name | 100.00% | 2 / 2 | 0 | 0 | 0 |
| improved | total_amount | 100.00% | 2 / 2 | 0 | 0 | 0 |
| robust | invoice_number | 50.00% | 1 / 2 | 1 | 0 | 0 |
| robust | invoice_date | 100.00% | 2 / 2 | 0 | 0 | 0 |
| robust | vendor_name | 50.00% | 1 / 2 | 1 | 0 | 0 |
| robust | total_amount | 100.00% | 2 / 2 | 0 | 0 | 0 |

## Pipeline notes

- `baseline` retains the original 2x resize, grayscale, Gaussian blur, adaptive threshold, morphological opening, and Tesseract PSM 6 path.
- `improved` uses CLAHE contrast enhancement, sharpening, adaptive and Otsu threshold variants, and Tesseract PSM 6/11. It selects the candidate with the highest mean token confidence. This costs up to four OCR passes per invoice; confidence is a heuristic and must be judged against labeled accuracy.
- `robust` attempts conservative four-corner document detection and perspective correction, deskews when near-horizontal lines indicate a small rotation, upscales small images, applies denoising, CLAHE and sharpening, then tries adaptive/Otsu variants with PSM 4/6/11. It can cost up to six OCR passes; confidence remains a selection heuristic, not proof of correctness.
