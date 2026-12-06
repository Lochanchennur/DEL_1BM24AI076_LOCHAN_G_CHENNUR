import unittest

from lab1 import _balanced_split, run_gradient_descent_demo


class GradientDescentDemoTests(unittest.TestCase):
    def test_all_update_strategies_fit_the_same_dataset(self):
        results = run_gradient_descent_demo(epochs=100, seed=7)

        self.assertEqual([result["method"] for result in results], ["batch", "stochastic", "mini-batch"])
        self.assertTrue(all(result["final_mse"] < 0.2 for result in results))

    def test_update_counts_reflect_batch_sizes(self):
        results = run_gradient_descent_demo(epochs=3)

        self.assertEqual([result["updates"] for result in results], [3, 24, 12])

    def test_stratified_split_is_disjoint_and_class_balanced(self):
        labels = [label for label in range(3) for _ in range(10)]
        train, validation = _balanced_split(labels, train_size=12, val_size=6, seed=3)

        self.assertEqual(len(train), 12)
        self.assertEqual(len(validation), 6)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual([sum(labels[index] == label for index in train) for label in range(3)], [4, 4, 4])
        self.assertEqual([sum(labels[index] == label for index in validation) for label in range(3)], [2, 2, 2])


if __name__ == "__main__":
    unittest.main()
