"""Regex based invoice extraction and validation helpers."""

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation


MISSING = None
FIELDS = ("invoice_number", "invoice_date", "vendor_name", "total_amount")


def _first_match(text, patterns):
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).strip()
    return MISSING


def extract_invoice_number(text):
    return _first_match(text, [
        r"\bInvoice\s*(?:Number|No\.?|#)[\W_]*\s*([A-Z0-9][A-Z0-9/-]*)",
        r"\bInv\.?\s*(?:No\.?|#)[\W_]*\s*([A-Z0-9][A-Z0-9/-]*)",
        r"^\s*(?:YOUR\s+)?No\.?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]*)\s*$",
    ])


def extract_invoice_date(text):
    value = _first_match(text, [
        r"\b(?:Invoice\s*Date|Issue\s*Date|Date)[\W_]*\s*"
        r"([0-9]{1,4}[./-][0-9]{1,2}[./-][0-9]{1,4}|"
        r"[0-9]{1,2}\s+[A-Za-z]{3,9},?\s+[0-9]{4}|"
        r"[A-Za-z]{3,9}\s+[0-9]{1,2},?\s+[0-9]{4})",
    ])
    if value is None:
        return None

    value = re.sub(r"\s+", " ", value.replace(",", " ")).strip()
    formats = (
        "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d", "%Y/%m/%d",
        "%m/%d/%Y", "%d/%m/%y", "%d-%m-%y", "%d %B %Y", "%d %b %Y",
        "%B %d %Y", "%b %d %Y",
    )
    for date_format in formats:
        try:
            return datetime.strptime(value, date_format).date().isoformat()
        except ValueError:
            continue
    return value


def extract_total_amount(text):
    value = _first_match(text, [
        r"\b(?:Grand\s*Total|Total\s*Amount|Amount\s*Due|Total\s*Due)"
        r"[\W_]*\s*([$\u20ac\u00a3\u20b9]?\s*-?[0-9][0-9,]*(?:\.[0-9]{1,2})?)",
        r"^\s*Total\b[\W_]*\s*([$\u20ac\u00a3\u20b9]?\s*-?[0-9][0-9,]*(?:\.[0-9]{1,2})?)\s*$",
    ])
    return value.strip() if value else None


def extract_vendor_name(text):
    ignored = re.compile(
        r"\binvoice\s*(?:number|no\.?|#)|^\s*invoice\b|^\s*inv\.?\s*(?:no\.?|#)|"
        r"\bbill(?:ed)?\s*to\b|\bship\s*to\b|\bdate\s*:|^\s*(?:date|number|no\.?|total|subtotal|"
        r"tax|gst|vat|description|item|quantity|qty|amount)\b|"
        r"phone|email|address|page\s+\d|\blogo\b|^your\b|"
        r"your\s+no\.?\s+\d|payment\s+method|bank\s+details|authorized\s+signature",
        re.IGNORECASE,
    )
    lines = [
        re.sub(r"\s+", " ", line).strip(" \t:;|,-")
        for line in text.splitlines()
    ]
    invoice_number = extract_invoice_number(text)
    invoice_number_key = invoice_number.casefold() if invoice_number else None

    def candidate_name(line):
        """Return a plausible name line, excluding invoice labels and table rows."""
        if re.match(r"^\s*\d+\s+\S", line):
            return None
        line = re.sub(r"^[^A-Za-z]+", "", line).strip()
        if not line or ignored.search(line):
            return None
        if invoice_number_key and line.casefold() == invoice_number_key:
            return None
        line = re.sub(r"\s+\binvoice\b\s*$", "", line, flags=re.IGNORECASE).strip()
        if re.match(r"^no\.?\s*(?:[:#-]|$)", line, re.IGNORECASE):
            return None
        if re.match(r"^\d+[.)]?\s+", line):
            return None
        if len(line) < 2 or re.fullmatch(r"[\W\d_]+", line):
            return None
        return line[:255]

    # Prefer names explicitly marked as the sender or supplier.
    for index, line in enumerate(lines):
        from_match = re.search(r"\b(?:from|vendor(?:\s+name)?|supplier(?:\s+name)?|seller|sold\s+by)\b\s*:?", line, re.IGNORECASE)
        if from_match:
            sender = line[from_match.end():].strip()
            sender_name = candidate_name(sender)
            if sender_name:
                return sender_name
            candidates = [
                candidate_name(candidate)
                for candidate in lines[index + 1:index + 5]
            ]
            candidates = [candidate for candidate in candidates if candidate]
            prior_label = lines[index - 1].lower() if index > 0 else ""
            bill_to_precedes_sender = (
                re.search(r"bill(?:ed)?\s*to", line, re.IGNORECASE) is not None
                or re.search(r"bill(?:ed)?\s*to", prior_label, re.IGNORECASE) is not None
            )
            if candidates:
                candidate_index = 1 if bill_to_precedes_sender and len(candidates) > 1 else 0
                return candidates[min(candidate_index, len(candidates) - 1)]

    recipient_or_table = re.compile(
        r"\b(?:bill(?:ed)?\s*to|ship\s*to)\b|\bitem\s+description\b|"
        r"\bdescription\s+(?:price|quantity|qty|amount)\b",
        re.IGNORECASE,
    )
    stop_index = next(
        (index for index, line in enumerate(lines) if recipient_or_table.search(line)),
        len(lines),
    )
    header_candidates = [
        candidate_name(line) for line in lines[:stop_index]
    ]
    header_candidates = [candidate for candidate in header_candidates if candidate]
    if header_candidates:
        return header_candidates[0]

    total_indexes = [
        index for index, line in enumerate(lines)
        if re.search(r"\b(?:grand\s*total|total\s*(?:amount|due)|amount\s*due)\b", line, re.IGNORECASE)
    ]
    if total_indexes:
        footer_candidates = [
            candidate_name(line) for line in lines[total_indexes[-1] + 1:]
        ]
        footer_candidates = [candidate for candidate in footer_candidates if candidate]
        if footer_candidates:
            return footer_candidates[0]

    # Last-resort scan for layouts without clear header, sender, or totals sections.
    for line in lines:
        if recipient_or_table.search(line):
            continue
        candidate = candidate_name(line)
        if candidate:
            return candidate
    return None


def validate_invoice_data(data):
    """Return normalized field values and field-level validation errors."""
    normalized = {key: data.get(key) for key in FIELDS}
    errors = {}
    for field, value in normalized.items():
        if value is None or not str(value).strip():
            errors[field] = "Value was not found."

    invoice_number = normalized["invoice_number"]
    if invoice_number is not None:
        invoice_number = str(invoice_number).strip()
        if len(invoice_number) > 100:
            errors["invoice_number"] = "Must be 100 characters or fewer."
        normalized["invoice_number"] = invoice_number

    vendor = normalized["vendor_name"]
    if vendor is not None:
        vendor = re.sub(r"\s+", " ", str(vendor)).strip()
        if not vendor or len(vendor) > 255:
            errors["vendor_name"] = "Must contain 1 to 255 characters."
        normalized["vendor_name"] = vendor or None

    date_value = normalized["invoice_date"]
    if date_value:
        try:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(date_value)):
                raise ValueError
            datetime.strptime(date_value, "%Y-%m-%d")
        except ValueError:
            errors["invoice_date"] = "Date must be a real date in YYYY-MM-DD format."

    amount = normalized["total_amount"]
    if amount:
        cleaned = re.sub(r"[$\u20ac\u00a3\u20b9\s,]", "", str(amount))
        try:
            number = Decimal(cleaned)
            if not number.is_finite() or number < 0:
                raise InvalidOperation
            normalized["total_amount"] = format(number, ".2f")
        except (InvalidOperation, ValueError):
            errors["total_amount"] = "Amount must be a non-negative number."

    return {"fields": normalized, "errors": errors, "is_valid": not errors}


def extract_invoice_data(text):
    """Extract fields and return values alongside validation status."""
    raw = {
        "invoice_number": extract_invoice_number(text),
        "invoice_date": extract_invoice_date(text),
        "vendor_name": extract_vendor_name(text),
        "total_amount": extract_total_amount(text),
    }
    result = validate_invoice_data(raw)
    return {**result["fields"], "errors": result["errors"], "is_valid": result["is_valid"]}
