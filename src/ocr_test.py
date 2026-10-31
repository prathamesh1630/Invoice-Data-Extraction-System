import os
from pathlib import Path

import cv2
import numpy as np
import pytesseract


# ---------------------------------------------------------
# Tesseract configuration
# ---------------------------------------------------------

TESSERACT_PATH = os.getenv(
    "TESSERACT_PATH",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


# ---------------------------------------------------------
# Find sample invoice
# ---------------------------------------------------------

def get_sample_image():
    """
    Automatically finds the first supported image
    inside data/sample_data/.
    """

    project_root = Path(__file__).resolve().parent.parent

    sample_folder = project_root / "data" / "sample_data"

    supported_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
        ".tiff",
        ".tif"
    }

    images = [
        file for file in sample_folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in supported_extensions
    ]

    if not images:
        raise FileNotFoundError(
            "No invoice image found inside data/sample_data/"
        )

    return images[0]


# ---------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------

def preprocess_image(image_path, pipeline="baseline"):
    """
    Preprocess invoice image before OCR.

    Steps:
    1. Read image
    2. Resize image
    3. Convert to grayscale
    4. Reduce noise
    5. Apply adaptive thresholding
    6. Apply morphological opening
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    if pipeline == "improved":
        return _preprocess_improved(image)
    if pipeline == "robust":
        return _robust_variants(image)[0]
    if pipeline != "baseline":
        raise ValueError("pipeline must be 'baseline', 'improved', or 'robust'")

    # Keep the original baseline operations unchanged for a fair comparison.
    # Resize
    height, width = image.shape[:2]

    image = cv2.resize(
        image,
        (width * 2, height * 2),
        interpolation=cv2.INTER_CUBIC
    )

    # Convert to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Reduce noise
    denoised = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # Adaptive thresholding
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    # Morphological opening
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    processed = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    return processed


def _preprocess_improved(image):
    """Create a contrast-enhanced adaptive-threshold image for OCR."""
    height, width = image.shape[:2]
    scale = min(2.0, 4000 / max(height, width))
    if scale > 1:
        image = cv2.resize(
            image,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    sharpened = cv2.addWeighted(contrast, 1.5, cv2.GaussianBlur(contrast, (0, 0), 2), -0.5, 0)
    block_size = 31
    if min(sharpened.shape[:2]) < block_size:
        block_size = max(3, min(sharpened.shape[:2]) // 2 * 2 - 1)
    return cv2.adaptiveThreshold(
        sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        block_size, 11,
    )


def _improved_variants(image_path):
    """Return adaptive and global-threshold variants for differing scans."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")
    adaptive = _preprocess_improved(image)
    height, width = image.shape[:2]
    scale = min(2.0, 4000 / max(height, width))
    if scale > 1:
        image = cv2.resize(
            image,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, otsu = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (adaptive, otsu)


def assess_image_quality(image_path):
    """Return a user-facing warning when image size, focus, or contrast is poor."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    warnings = []
    if min(height, width) < 300 or max(height, width) < 500:
        warnings.append("The image is small; fine invoice text may be difficult to read.")
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 35:
        warnings.append("The image appears blurry; use a sharper scan if possible.")
    if gray.std() < 25:
        warnings.append("The image has low contrast; use a clearer, well-lit image if possible.")
    if warnings:
        return "Image quality warning: " + " ".join(warnings)
    return None


def _order_document_points(points):
    """Order four page corners as top-left, top-right, bottom-right, bottom-left."""
    ordered = np.zeros((4, 2), dtype="float32")
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]
    return ordered


def _correct_document_perspective(image):
    """Warp a clearly visible quadrilateral page; otherwise keep the whole image."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    image_area = float(height * width)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        area_ratio = cv2.contourArea(corners) / image_area
        if len(corners) != 4 or not cv2.isContourConvex(corners):
            continue
        if not 0.25 <= area_ratio <= 0.985:
            continue

        source = _order_document_points(corners.reshape(4, 2).astype("float32"))
        top_width = np.linalg.norm(source[1] - source[0])
        bottom_width = np.linalg.norm(source[2] - source[3])
        left_height = np.linalg.norm(source[3] - source[0])
        right_height = np.linalg.norm(source[2] - source[1])
        target_width = int(max(top_width, bottom_width))
        target_height = int(max(left_height, right_height))
        if min(target_width, target_height) < 20:
            continue

        destination = np.array([
            [0, 0], [target_width - 1, 0],
            [target_width - 1, target_height - 1], [0, target_height - 1],
        ], dtype="float32")
        transform = cv2.getPerspectiveTransform(source, destination)
        return cv2.warpPerspective(image, transform, (target_width, target_height))
    return image


def _deskew_image(gray):
    """Correct small rotations using near-horizontal edges when they are reliable."""
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=60,
        minLineLength=max(40, gray.shape[1] // 8), maxLineGap=20,
    )
    if lines is None:
        return gray

    angles = []
    for line in lines[:, 0]:
        x1, y1, x2, y2 = line
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if abs(angle) <= 15 and abs(angle) >= 0.5:
            angles.append(angle)
    if not angles:
        return gray

    skew = float(np.median(angles))
    if not 0.5 <= abs(skew) <= 12:
        return gray
    height, width = gray.shape[:2]
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), skew, 1.0)
    return cv2.warpAffine(
        gray, transform, (width, height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _robust_variants(image):
    """Build threshold variants after conservative geometry and image enhancement."""
    image = _correct_document_perspective(image)
    height, width = image.shape[:2]
    scale = min(4.0, 1800 / max(height, width))
    if scale > 1:
        image = cv2.resize(
            image, (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 45, 45)
    gray = _deskew_image(gray)
    contrast = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    sharpened = cv2.addWeighted(
        contrast, 1.5, cv2.GaussianBlur(contrast, (0, 0), 1.5), -0.5, 0
    )

    shortest_side = min(sharpened.shape[:2])
    block_size = min(51, shortest_side if shortest_side % 2 else shortest_side - 1)
    block_size = max(3, block_size)
    adaptive = cv2.adaptiveThreshold(
        sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block_size, 11,
    )
    _, otsu = cv2.threshold(
        sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return adaptive, otsu


# ---------------------------------------------------------
# OCR
# ---------------------------------------------------------

def _read_ocr_candidate(image, config):
    """Read text and token confidence while preserving OCR line boundaries."""
    result = pytesseract.image_to_data(
        image, config=config, output_type=pytesseract.Output.DICT
    )
    lines = {}
    confidences = []
    for index, token in enumerate(result.get("text", [])):
        token = token.strip()
        if not token:
            continue
        key = (
            result["block_num"][index],
            result["par_num"][index],
            result["line_num"][index],
        )
        lines.setdefault(key, []).append(token)
        try:
            confidence = float(result["conf"][index])
            if confidence >= 0:
                confidences.append(confidence)
        except (ValueError, TypeError, IndexError):
            pass
    text = "\n".join(" ".join(tokens) for tokens in lines.values())
    average_confidence = sum(confidences) / len(confidences) if confidences else -1
    return text, average_confidence


def extract_text(image_path, pipeline="baseline"):
    """
    Preprocess image using OpenCV and
    extract text using Tesseract OCR.
    """

    if pipeline == "baseline":
        processed_image = preprocess_image(image_path, pipeline="baseline")
        return pytesseract.image_to_string(processed_image, config="--psm 6")
    if pipeline == "robust":
        source = cv2.imread(str(image_path))
        if source is None:
            raise ValueError(f"Unable to read image: {image_path}")
        candidates = []
        for image in _robust_variants(source):
            for page_mode in (4, 6, 11):
                text, confidence = _read_ocr_candidate(
                    image, f"--oem 3 --psm {page_mode}"
                )
                candidates.append((confidence, len(text.strip()), text))
        return max(candidates, key=lambda item: (item[0], item[1]))[2]
    if pipeline != "improved":
        raise ValueError("pipeline must be 'baseline', 'improved', or 'robust'")

    candidates = []
    for image in _improved_variants(image_path):
        for page_mode in (6, 11):
            text, confidence = _read_ocr_candidate(image, f"--oem 3 --psm {page_mode}")
            candidates.append((confidence, len(text.strip()), text))
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":

    try:

        image_path = get_sample_image()

        print(f"Processing: {image_path.name}")
        print("=" * 60)

        text = extract_text(image_path)

        print("Extracted Text:")
        print("=" * 60)
        print(text)

    except Exception as error:

        print(f"Error: {error}")
