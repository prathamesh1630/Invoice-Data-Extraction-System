from flask import Flask, render_template, request

from src.invoice_parse import extract_invoice_data

from src.ocr_test import extract_text
from db import save_invoice

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        uploaded_file = request.files["invoice"]

        file_path = "uploads/"+ uploaded_file.filename

        uploaded_file.save(file_path)

        text = extract_text(file_path)

        data = extract_invoice_data(text)

        save_invoice(data)

        return render_template(
            "index.html",
            invoice_number=data["invoice_number"],
            invoice_date=data["invoice_date"],
            vendor_name=data["vendor_name"],
            total_amount=data["total_amount"]
        )
    
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)