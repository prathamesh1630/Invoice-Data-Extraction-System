"""Optional, read-only smoke test for a configured MySQL server."""

import os
import unittest

from db import get_connection


@unittest.skipUnless(os.getenv("RUN_DB_INTEGRATION") == "1", "set RUN_DB_INTEGRATION=1 to check a live MySQL connection")
class MySQLConnectionSmokeTest(unittest.TestCase):
    def test_connection_can_execute_read_only_query(self):
        connection = get_connection()
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                self.assertEqual(cursor.fetchone()[0], 1)
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
