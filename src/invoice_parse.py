
import re

def extract_invoice_number(text):
    patterns = [
        r"Invoice\s*Number\s*:?\s*([\w-]+)",
        r"Invoice\s*No\s*:?\s*([\w-]+)",
        r"Invoice\s*#\s*:?\s*([\w-]+)"
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            return match.group(1)

    return "Not Found"

def extract_invoice_date(text):
    patterns = [
        r"Invoice\s*Date\s*:?\s*([0-9-/.]+)",
        r"Issue\s*Date\s*:?\s*([0-9-/.]+)",
        r"Date\s*:?\s*([0-9-/.]+)"
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            return match.group(1)

    return "Not Found"

def extract_total_amount(text):
    patterns = [
        r"Total\s*Amount\s*:?\s*([0-9,]+\.?\d*)",
        r"Grand\s*Total\s*:?\s*([0-9,]+\.?\d*)",
        r"Amount\s*Due\s*:?\s*([0-9,]+\.?\d*)"
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            return match.group(1)

    return "Not Found"

def extract_vendor_name(text):
    lines = text.split("\n")

    company_keywords = [
        "pvt",
        "ltd",
        "llp",
        "private",
        "technologies",
        "solutions",
        "corp",
        "corporation",
        "inc"
    ]

    for line in lines[:15]:
        line = line.strip()

        if not line:
            continue

        if any(keyword in line.lower() for keyword in company_keywords):
            return line

    for line in lines[:15]:
        line = line.strip()

        if line:
            return line

    return "Not Found"

def extract_invoice_data(text):
    return {
        "invoice_number": extract_invoice_number(text),
        "invoice_date": extract_invoice_date(text),
        "vendor_name": extract_vendor_name(text),
        "total_amount": extract_total_amount(text)
    }

sample_text = """
ABC Technologies Pvt Ltd

Invoice Number : INV-2026-001
Invoice Date : 19/06/2026

TOTAL AMOUNT 12,095.00
"""
if __name__ == "__main__":
    print(extract_invoice_data(sample_text))