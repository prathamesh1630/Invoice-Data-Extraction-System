"""MySQL access for the existing invoice_db.invoices table."""

import logging
import os

from dotenv import load_dotenv
import pymysql


load_dotenv()

logger = logging.getLogger(__name__)


class DuplicateInvoiceError(Exception):
    """Raised when an invoice number violates the table's UNIQUE constraint."""


def get_connection():
    """Open a MySQL connection from environment-based configuration."""
    required = ("DB_HOST", "DB_PORT", "DB_USER", "DB_PASSWORD", "DB_NAME")
    missing = [name for name in required if os.getenv(name) is None or (
        name != "DB_PASSWORD" and not os.getenv(name, "").strip()
    )]
    if missing:
        names = ", ".join(missing)
        raise ValueError(
            f"Missing required database environment variable(s): {names}. "
            "Set them in the project .env file or process environment."
        )

    try:
        port = int(os.getenv("DB_PORT"))
    except ValueError as exc:
        raise ValueError("DB_PORT must be a valid port number.") from exc
    if not 1 <= port <= 65535:
        raise ValueError("DB_PORT must be between 1 and 65535.")

    return pymysql.connect(
        host=os.getenv("DB_HOST"),
        port=port,
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME"),
        connect_timeout=5,
        charset="utf8mb4",
        autocommit=False,
    )


def _fetch_all(query, values=()):
    connection = None
    try:
        connection = get_connection()
        with connection.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute(query, values)
            return cursor.fetchall()
    except Exception:
        logger.exception("Could not read invoice data")
        raise
    finally:
        if connection is not None:
            connection.close()


def _fetch_one(query, values=()):
    connection = None
    try:
        connection = get_connection()
        with connection.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute(query, values)
            return cursor.fetchone()
    except Exception:
        logger.exception("Could not read invoice data")
        raise
    finally:
        if connection is not None:
            connection.close()


def save_invoice(data):
    """Insert invoice fields without replacing an existing unique invoice number."""
    required_keys = ("invoice_number", "invoice_date", "vendor_name", "total_amount")
    values = tuple(data.get(key) for key in required_keys)
    if any(value is None or not str(value).strip() for value in values):
        raise ValueError("All four invoice fields must be present before saving.")

    connection = None
    try:
        connection = get_connection()
        with connection.cursor() as cursor:
            cursor.execute(
                """INSERT INTO invoices
                   (invoice_number, invoice_date, vendor_name, total_amount)
                   VALUES (%s, %s, %s, %s)""",
                values,
            )
        connection.commit()
        logger.info("Invoice %s saved", values[0])
    except pymysql.err.IntegrityError as exc:
        if connection is not None:
            connection.rollback()
        if exc.args and exc.args[0] == 1062:
            logger.info("Duplicate invoice number rejected: %s", values[0])
            raise DuplicateInvoiceError(values[0]) from exc
        logger.exception("Invoice integrity check failed")
        raise
    except Exception:
        if connection is not None:
            connection.rollback()
        logger.exception("Could not save invoice")
        raise
    finally:
        if connection is not None:
            connection.close()


def get_dashboard_summary(recent_limit=5):
    """Return totals and recent rows derived from the database."""
    connection = None
    try:
        connection = get_connection()
        with connection.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute(
                """SELECT COUNT(*) AS invoice_count,
                          COALESCE(SUM(total_amount), 0) AS total_value,
                          COALESCE(AVG(total_amount), 0) AS average_value
                   FROM invoices"""
            )
            summary = cursor.fetchone()
            cursor.execute(
                """SELECT id, invoice_number, invoice_date, vendor_name, total_amount
                   FROM invoices ORDER BY id DESC LIMIT %s""",
                (max(1, min(int(recent_limit), 100)),),
            )
            summary["recent_invoices"] = cursor.fetchall()
            return summary
    except Exception:
        logger.exception("Could not load invoice dashboard")
        raise
    finally:
        if connection is not None:
            connection.close()


def _date_expression():
    """Parse common legacy VARCHAR date formats for date filtering."""
    return "COALESCE(" + ", ".join(
        f"STR_TO_DATE(invoice_date, '{date_format}')"
        for date_format in (
            "%%Y-%%m-%%d", "%%d/%%m/%%Y", "%%m/%%d/%%Y",
            "%%d-%%m-%%Y", "%%d.%%m.%%Y",
        )
    ) + ")"


def list_invoices(search="", date_from=None, date_to=None, page=1, page_size=10):
    """Search and paginate invoices using parameterized SQL."""
    filters = []
    values = []
    if search:
        term = f"%{search.strip()}%"
        filters.append("(invoice_number LIKE %s OR vendor_name LIKE %s)")
        values.extend((term, term))

    date_sql = _date_expression()
    if date_from:
        filters.append(f"{date_sql} >= %s")
        values.append(date_from)
    if date_to:
        filters.append(f"{date_sql} <= %s")
        values.append(date_to)

    where_clause = " WHERE " + " AND ".join(filters) if filters else ""
    connection = None
    try:
        connection = get_connection()
        with connection.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute("SELECT COUNT(*) AS total FROM invoices" + where_clause, tuple(values))
            total = cursor.fetchone()["total"]
            page_size = max(1, min(int(page_size), 100))
            total_pages = max(1, (total + page_size - 1) // page_size)
            page = max(1, min(int(page), total_pages))
            offset = (page - 1) * page_size
            cursor.execute(
                """SELECT id, invoice_number, invoice_date, vendor_name, total_amount
                   FROM invoices""" + where_clause + " ORDER BY id DESC LIMIT %s OFFSET %s",
                tuple(values) + (page_size, offset),
            )
            invoices = cursor.fetchall()
            return {
                "invoices": invoices,
                "total": total,
                "page": page,
                "page_size": page_size,
                "total_pages": total_pages,
            }
    except Exception:
        logger.exception("Could not list invoices")
        raise
    finally:
        if connection is not None:
            connection.close()


def get_invoice(invoice_id):
    """Fetch one invoice by its primary key."""
    return _fetch_one(
        """SELECT id, invoice_number, invoice_date, vendor_name, total_amount
           FROM invoices WHERE id = %s""",
        (invoice_id,),
    )


def delete_invoice(invoice_id):
    """Delete one explicitly selected invoice; return False when it no longer exists."""
    connection = None
    try:
        connection = get_connection()
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM invoices WHERE id = %s", (invoice_id,))
            deleted = cursor.rowcount == 1
        connection.commit()
        return deleted
    except Exception:
        if connection is not None:
            connection.rollback()
        logger.exception("Could not delete invoice id %s", invoice_id)
        raise
    finally:
        if connection is not None:
            connection.close()


def export_invoices():
    """Read invoice fields for CSV export, retaining invoice numbers as text."""
    return _fetch_all(
        """SELECT invoice_number, invoice_date, vendor_name, total_amount
           FROM invoices ORDER BY id DESC"""
    )
