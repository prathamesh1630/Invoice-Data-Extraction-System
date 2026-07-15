import pymysql

def get_connection():

    print("Inside get_connection")

    connection = pymysql.connect(
        host="127.0.0.1",
        port=3306,
        user="root",
        password="root",
        database="invoice_db",
        connect_timeout=5
    )

    print("Connection established")

    return connection

def save_invoice(data):
    try:
        connection = get_connection()
        cursor = connection.cursor()

        query = """
        INSERT INTO invoices
        (invoice_number, invoice_date, vendor_name, total_amount)
        VALUES (%s, %s, %s, %s)
        """

        values = (
            data["invoice_number"],
            data["invoice_date"],
            data["vendor_name"],
            data["total_amount"].replace(",", "")
        )

        cursor.execute(query, values)
        connection.commit()

        print("Invoice saved successfully!")

    except Exception as e:
        print("ERROR:")
        print(e)

    finally:
        cursor.close()
        connection.close()