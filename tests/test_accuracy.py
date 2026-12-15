import unittest
from check_accuracy import matches, metrics


class EvaluationTests(unittest.TestCase):
    def test_duplicate_prediction_counts_once(self):
        box = [0, 0, 30, 40]
        self.assertEqual(matches([box, box], [box]), (1, 1, 0))

    def test_no_predictions(self):
        result = metrics(0, 0, 2)
        self.assertIsNone(result["precision"])
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["f1"], 0)

    def test_accuracy(self):
        self.assertEqual(metrics(10, 0, 10, 20)["accuracy"], .75)
