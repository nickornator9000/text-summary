import evaluate
from text_summary.evaluation.SummaryEvaluator import SummaryEvaluator

class RougeEvaluator(SummaryEvaluator):
    def __init__(self, rouge_types: list = ["rouge1", "rouge2", "rougeL", "rougeLsum"], use_aggregator: bool = True):
        super().__init__()
        self.rouge_types = rouge_types
        self.use_aggregator = use_aggregator
    
    def compute(
        self,
        sources,
        predictions,
        references
    ):
        """
        sources: Original Input Text
        predictions: Generated Summaries from the model
        references: Ground truth summaries
        """
        rouge = evaluate.load('rouge', keep_in_memory=True)
        results = rouge.compute(predictions=predictions, references=references,rouge_types=self.rouge_types, use_aggregator=self.use_aggregator)
        return results