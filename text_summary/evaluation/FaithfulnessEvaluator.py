from summac.model_summac import SummaCZS, SummaCConv
from text_summary.evaluation.SummaryEvaluator import SummaryEvaluator
import numpy as np
import torch
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')

class FaithfulnessEvaluator(SummaryEvaluator):
    """
    Specific evaluator for summedits dataset
    """
    def __init__(self, models=["vitc"], bins='percentile', granularity="sentence", nli_labels="e", start_file="default", agg="mean"):
        super().__init__()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_conv = SummaCConv(models=models, bins=bins, granularity=granularity, nli_labels=nli_labels, device=device, start_file=start_file, agg=agg)
    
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
        score = self.model_conv.score(sources, predictions)

        results = {"faithfulness_scores": score["scores"], "mean_faithfulness": np.mean(score["scores"])}

        return results

"""     
To make this run, you'll need to fix the summac library with the following:

Here is the incorect code:File: .venv/Lib/site-packages/summac/model_summac.py
    batch_tokens = self.tokenizer.batch_encode_plus(list(zip(batch_prems, batch_hypos)), padding=True, truncation=True, max_length=self.max_input_length, return_tensors="pt", truncation_strategy="only_first")
Here is the correct code:            
    batch_tokens = self.tokenizer.batch_encode_plus(list(zip(batch_prems, batch_hypos)), padding=True, truncation="only_first", max_length=self.max_input_length, return_tensors="pt")
"""