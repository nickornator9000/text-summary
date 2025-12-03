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
        predictions = np.where(predictions < 0, pad_token_id, predictions)
        decoded_preds = pc.batch_decode(predictions, skip_special_tokens=True)
        
        label_ids = np.array(label_ids)
        label_ids = label_ids.astype(np.int64)
        labels = np.where(label_ids != -100, label_ids, pad_token_id)
        decoded_labels = pc.batch_decode(labels, skip_special_tokens=True)
        
        sources = dataset["sources"] if "sources" in dataset.column_names else [""] * len(decoded_preds)
        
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