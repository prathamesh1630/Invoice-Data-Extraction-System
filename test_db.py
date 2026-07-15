from db import get_connection
from db import save_invoice

print("Starting...")

try:
    conn = get_connection()

    print("Database Connected Successfully")

    conn.close()

    data = {
    "invoice_number": "INV-2026-002",
    "invoice_date": "19/06/2026",
    "vendor_name": "ABC Technologies Pvt Ltd",
    "total_amount": "12095.00"
    }


    save_invoice(data)

except Exception as e:
    print("ERROR:")
    print(e)

print("Finished")