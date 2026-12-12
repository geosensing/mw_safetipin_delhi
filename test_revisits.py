import unittest

from revisits import aligned, candidates, features, nearest


class RevisitTest(unittest.TestCase):
    def test_direction(self):
        for angle, ok in [(20, True), (21, False), (None, False), (-1, False)]:
            self.assertEqual(aligned(dict(heading=350), dict(heading=angle)), ok)

    def test_filter_before_nearest(self):
        a = dict(uuid="a", osmid="1", heading=0)
        b = dict(a, uuid="b")
        pairs = [(1, a, dict(b, osmid="2")), (2, a, dict(b, heading=180)), (25, a, b)]
        self.assertEqual(list(nearest(pairs, 25)), [(25, a, b)])
        self.assertFalse(list(nearest(pairs, 10)))

    def test_distance_and_window(self):
        a = dict(year=2015, month=1, day=1, lat=28.6, lon=77.2)
        b = dict(a, year=2017, lat=28.6001)
        pairs = list(candidates([a, b, dict(b, year=1970), dict(b, lat=28.61)]))
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(pairs[0][0], 11.08, places=1)

    def test_missing_not_zero(self):
        row = {"Total": 200, "Road": 20, "Sidewalk": 0, "Street-Light": None}
        with self.assertRaises(ValueError):
            features(row)
        row["Street-Light"] = 1
        self.assertEqual(features(row)["Street-Light"], 0.5)
