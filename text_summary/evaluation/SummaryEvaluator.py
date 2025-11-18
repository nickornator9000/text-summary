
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
        Overwrite in child classes
        return a dictionary of metrics
        """
        return {}