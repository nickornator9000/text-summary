import unittest
import evaluate

from text_summary.evaluation.RougeEvaluator import RougeEvaluator

#Tests are from https://huggingface.co/spaces/evaluate-metric/rouge/blob/main/README.md#values-from-popular-papers
class TestRougeEvaluator(unittest.TestCase):

    def test_setup(self):
        evaluate.load('exact_match').compute(references=['hello'], predictions=['hello'])

    def test_rouge_1(self):
        evaluator = RougeEvaluator(rouge_types=["rouge1","rouge2","rougeL","rougeLsum"])
        predictions = ["hello there", "general kenobi"]
        references = ["hello there", "general kenobi"]
        results = evaluator.compute(sources=None,predictions=predictions,references=references)
 
        self.assertEqual(len(results), 4, "Should have exactly 4 ROUGE metrics")
        self.assertEqual(results['rouge1'], 1.0)
        self.assertEqual(results['rouge2'], 1.0)
        self.assertEqual(results['rougeL'], 1.0)
        self.assertEqual(results['rougeLsum'], 1.0)

    def test_rouge_2(self):
        evaluator = RougeEvaluator()
        predictions = ["hello there", "general kenobi"]
        references = [["hello", "there"], ["general kenobi", "general yoda"]]
        results = evaluator.compute(sources=None,predictions=predictions,references=references)

        self.assertEqual(len(results), 4, "Should have exactly 4 ROUGE metrics")
        self.assertAlmostEqual(results['rouge1'], 0.8333, places=4)
        self.assertEqual(results['rouge2'], 0.5)
        self.assertAlmostEqual(results['rougeL'], 0.8333, places=4)
        self.assertAlmostEqual(results['rougeLsum'], 0.8333, places=4)


if __name__ == '__main__':
    unittest.main()