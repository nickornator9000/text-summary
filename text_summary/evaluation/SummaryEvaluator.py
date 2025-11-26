
class SummaryEvaluator:
    """
    Needs to integrate with training loop should act as base class
    """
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
        return {}