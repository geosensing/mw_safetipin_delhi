import unittest

import pandas as pd

from interpret import composition


class CompositionTest(unittest.TestCase):
    def test_people_and_photos_have_different_denominators(self):
        data = pd.DataFrame(
            dict(
                person_count=[1, 2, 7],
                rider_count=[0, 1, 1],
                women_count=[0, 1, 1],
                men_count=[0, 1, 1],
                seen=[0, 1, 1],
            )
        )
        low, high = composition(data)
        self.assertEqual(low["presence_pct"], 50)
        self.assertEqual(low["constant_share_presence_pct"], 37.5)
        self.assertEqual(high["presence_pct"], 100)
        self.assertEqual(high["female_pct"], 50)
