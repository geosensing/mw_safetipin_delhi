import unittest

from inventory import period, summarize


class InventoryTest(unittest.TestCase):
    def test_window(self):
        cases = [
            (2013, 10, 31, "before"),
            (2013, 11, 1, "2013-11-01"),
            (2016, 1, 31, "2016-01-31"),
            (2016, 2, 1, "after"),
            (1970, 1, 1, "unknown"),
            (2015, None, None, "unknown"),
        ]
        for year, month, day, expected in cases:
            self.assertEqual(period(dict(year=year, month=month, day=day)), expected)

    def test_adjacent_frames(self):
        rows = [
            dict(source="A", year=2015, month=9, day=6, sequence_id=s)
            for s in ["x", "x", "y", None]
        ]
        self.assertEqual(list(summarize(rows)), [("A", "2015-09-06", 4, 2, 1)])
