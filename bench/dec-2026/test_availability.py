import unittest

from availability import free_windows


class AvailabilityTest(unittest.TestCase):
    def test_simple_bookings(self):
        self.assertEqual(free_windows((0, 10), [(2, 4), (6, 8)]), [(0, 2), (4, 6), (8, 10)])
