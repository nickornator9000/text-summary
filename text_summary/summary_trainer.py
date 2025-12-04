from typing import override
from transformers import Trainer, Seq2SeqTrainer
import numpy as np

class SummaryTransformerTrainer(Seq2SeqTrainer):
    
    def __init__(
        self,
        evaluator=None,
        eval_dataset=None,
        *args,
        **kwargs
    ):
        super(SummaryTransformerTrainer, self).__init__(eval_dataset=eval_dataset, *args, **kwargs)
        self.evaluator = evaluator
        self.eval_dataset = eval_dataset

    def _predict_metrics(self, dataset):
        prediction_output = self.predict(dataset, metric_key_prefix="custom")
        predictions = prediction_output.predictions
        label_ids = prediction_output.label_ids
        
        pc = self.processing_class
        pad_token_id = pc.pad_token_id

        pred_list = [
            [pad_token_id if token_id < 0 else int(token_id) for token_id in np.concatenate(pred).tolist()] 
            for pred in predictions
        ]
        decoded_preds = pc.batch_decode(pred_list, skip_special_tokens=True)
        
        label_list = [
            [int(token_id) if int(token_id) != -100 else pad_token_id for token_id in np.concatenate(label).tolist()]
            for label in label_ids
        ]
        decoded_labels = pc.batch_decode(label_list, skip_special_tokens=True)
        
        if hasattr(dataset, 'column_names'):
            column_names = list(dataset.column_names)
        else:
            column_names = []
        sources = dataset["sources"] if "sources" in column_names else [""] * len(decoded_preds)
        
        custom_metrics = self.evaluator.compute(
            sources=sources,
            predictions=decoded_preds,
            references=decoded_labels
        )

        return custom_metrics
        
    def train(self, *args, **kwargs):
        output = super(SummaryTransformerTrainer, self).train(*args, **kwargs)

        if self.evaluator and self.eval_dataset and output.metrics:
            custom_metrics = self._predict_metrics(self.eval_dataset)
            output.metrics.update({f"{k}": np.format_float_positional(v) for k, v in custom_metrics.items()})
        
        return output
    
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        update = super(SummaryTransformerTrainer, self).evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if self.evaluator and dataset:
            custom_metrics = self._predict_metrics(dataset)
            update.update({f"{k}": np.format_float_positional(v) for k, v in custom_metrics.items()})
        
        return update