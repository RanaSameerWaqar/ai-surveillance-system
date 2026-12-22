# Define repeatable regression checks.
import unittest
# Test scoring independently of inference.
from surveillance.evaluate import matches, metrics


# Exercise evaluation edge cases.
class EvaluationTests(unittest.TestCase):
    # Prevent duplicate predictions from inflating recall.
    def test_duplicate_prediction_counts_once(self):
        # Use one known rectangle.
        box = [0, 0, 30, 40]
        # Expect one true positive and one duplicate.
        self.assertEqual(matches([box, box], [box]), (1, 1, 0))

    # Check how an empty prediction set is reported.
    def test_no_predictions(self):
        # Simulate two missed objects.
        result = metrics(0, 0, 2)
        # Precision has no denominator.
        self.assertIsNone(result["precision"])
        # Both objects were missed.
        self.assertEqual(result["recall"], 0)
        # Missed objects reduce F1 to zero.
        self.assertEqual(result["f1"], 0)

    # Verify binary accuracy from all four counts.
    def test_accuracy(self):
        # Thirty correct decisions out of forty yield 75 percent.
        self.assertEqual(metrics(10, 0, 10, 20)["accuracy"], .75)
