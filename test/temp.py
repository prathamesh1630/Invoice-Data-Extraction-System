from src.ocr_test import extract_text
from src.invoice_parse import extract_invoice_data

text = extract_text(
    r"data\sample_data\85561a10-dc91-41fc-8b96-8d5dda91d07e.png"
)

data = extract_invoice_data(text)

print(data)