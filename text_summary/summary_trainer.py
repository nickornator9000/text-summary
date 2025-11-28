from transformers import Trainer, Seq2SeqTrainer
import numpy as np

class SummaryTransformerTrainer(Seq2SeqTrainer):
    
    def __init__(
        self,
        evaluator=None,
        *args,
        **kwargs
    ):
        super().__init__(*args,**kwargs)
        self.evaluator = evaluator

    def compute_metrics(
        self,
        eval_pred
    ):
        if self.evaluator is None:
            return {}
        predictions, labels = eval_pred

        if predictions.ndim == 3:
            predictions = np.argmax(predictions, axis=-1)

        decoded_preds = self.processing_class.batch_decode(predictions,skip_special_tokens=True)
        labels = np.where(labels!=-100,labels,self.processing_class.pad_token_id)
        decoded_labels = self.processing_class.batch_decode(labels,skip_special_tokens=True)
        sources = self.eval_dataset["sources"] if "sources" in self.eval_dataset.column_names else [""] * len(decoded_preds)

        return self.evaluator.compute(
            sources=sources,
            predictions=decoded_preds,
            references=decoded_labels
        )