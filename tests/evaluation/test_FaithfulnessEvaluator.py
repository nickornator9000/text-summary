import unittest
from text_summary.evaluation.FaithfulnessEvaluator import FaithfulnessEvaluator

#Used test cases from https://github.com/tingofurro/summac/blob/main/tests/test_summac.py
class TestFaithfulnessEvaluator(unittest.TestCase):

    def test_setup(self):
        test = FaithfulnessEvaluator()
        self.assertIsInstance(test, FaithfulnessEvaluator)
        
    def test_summac1(self):
        evaluator = FaithfulnessEvaluator()
        document = """Scientists are studying Mars to learn about the Red Planet and find landing sites for future missions.
                    One possible site, known as Arcadia Planitia, is covered instrange sinuous features.
                    The shapes could be signs that the area is actually made of glaciers, which are large masses of slow-moving ice.
                    Arcadia Planitia is in Mars' northern lowlands."""

        summary1 = "There are strange shape patterns on Arcadia Planitia. The shapes could indicate the area might be made of glaciers. This makes Arcadia Planitia ideal for future missions."
        score_conv1 = evaluator.compute([document], [summary1], references=None)
        faithfulnessScore = float(score_conv1["mean_faithfulness"])
        print("[Summary 1] SummacConv score: %.3f" % (faithfulnessScore)) # [Summary 1]  SummacConv score: 0.536
        self.assertAlmostEqual(faithfulnessScore, 0.536, places=3)

    def test_summac2(self):
        evaluator = FaithfulnessEvaluator()
        document = """Scientists are studying Mars to learn about the Red Planet and find landing sites for future missions.
                    One possible site, known as Arcadia Planitia, is covered instrange sinuous features.
                    The shapes could be signs that the area is actually made of glaciers, which are large masses of slow-moving ice.
                    Arcadia Planitia is in Mars' northern lowlands."""

        summary2 = "There are strange shape patterns on Arcadia Planitia. The shapes could indicate the area might be made of glaciers."
        score_conv2 = evaluator.compute([document], [summary2], references=None)
        faithfulnessScore = float(score_conv2["mean_faithfulness"])
        print("[Summary 2] SummacConv score: %.3f" % (faithfulnessScore)) # [Summary 2] SummacConv score: 0.709
        self.assertAlmostEqual(faithfulnessScore, 0.709, places=3)

if __name__ == '__main__':
    unittest.main()