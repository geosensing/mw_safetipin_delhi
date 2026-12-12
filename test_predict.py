import unittest

import numpy as np
import pandas as pd

from predict import spatial_folds


class SplitTest(unittest.TestCase):
    def test_buffer_and_shared_ways(self):
        data = pd.DataFrame(
            dict(
                lon=[77.2, 77.2001, 77.22, 77.23],
                lat=[28.6] * 4,
                osmid=["[1, 2]", None, "2", "3"],
            )
        )
        splits = list(spatial_folds(data))
        self.assertEqual(sorted(np.concatenate([t for _, t in splits])), list(range(4)))
        train = next(train for train, test in splits if 0 in test)
        self.assertEqual(train.tolist(), [3])
