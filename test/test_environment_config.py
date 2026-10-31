import os
import unittest
from unittest.mock import patch

import db


class DatabaseEnvironmentTests(unittest.TestCase):
    def test_missing_database_settings_name_variables_without_values(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                ValueError,
                r"DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME",
            ) as raised:
                db.get_connection()

        self.assertNotIn("test-only-secret", str(raised.exception))

    def test_connection_uses_all_database_environment_settings(self):
        settings = {
            "DB_HOST": "db.example.test",
            "DB_PORT": "3307",
            "DB_USER": "invoice_user",
            "DB_PASSWORD": "test-only-secret",
            "DB_NAME": "invoice_db",
        }
        with patch.dict(os.environ, settings, clear=True), patch(
            "db.pymysql.connect", return_value="connection"
        ) as connect:
            self.assertEqual(db.get_connection(), "connection")

        kwargs = connect.call_args.kwargs
        self.assertEqual(kwargs["host"], "db.example.test")
        self.assertEqual(kwargs["port"], 3307)
        self.assertEqual(kwargs["user"], "invoice_user")
        self.assertEqual(kwargs["password"], "test-only-secret")
        self.assertEqual(kwargs["database"], "invoice_db")

    def test_empty_password_is_allowed_but_invalid_port_is_rejected(self):
        settings = {
            "DB_HOST": "127.0.0.1",
            "DB_PORT": "70000",
            "DB_USER": "invoice_user",
            "DB_PASSWORD": "",
            "DB_NAME": "invoice_db",
        }
        with patch.dict(os.environ, settings, clear=True):
            with self.assertRaisesRegex(ValueError, "between 1 and 65535"):
                db.get_connection()


if __name__ == "__main__":
    unittest.main()
