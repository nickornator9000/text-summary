"""Utilities for hyperparameter grid search experiments."""

import gc
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import torch
import pandas as pd
import matplotlib.pyplot as plt
from datasets import Dataset, DatasetDict, load_dataset

from text_summary.visualization import plot_training_curves
from text_summary.SummarizationTransformer import SummarizationTransformer
from text_summary.evaluation.RougeEvaluator import RougeEvaluator


def load_data(
    dataset_name: str,
    config_name: Optional[str] = None,
    subset_ratio: float = 1.0,
    seed: int = 42,
) -> Tuple[DatasetDict, Dataset, Dataset]:
    """
        Tuple of (full dataset, train split, validation split)
    """

    if config_name is None and "cnn_dailymail" in dataset_name:
        config_name = "3.0.0"

    if config_name:
        ds = load_dataset(dataset_name, config_name)
    else:
        ds = load_dataset(dataset_name)

    train = ds["train"].shuffle(seed=seed)
    val = ds["validation"]

    if subset_ratio < 1.0:
        train = train.select(range(int(subset_ratio * len(train))))
        val = val.select(range(int(subset_ratio * len(val))))

    return ds, train, val


def cleanup_gpu() -> None:
    """
    Use between runs if you build a grid search notebook.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.ipc_collect()


def create_run_name(params: Dict[str, Any]) -> str:
    """
    Create a folder name for the saved run based on the hyperparams.
    """

    return f"temp{params['temperature']}_cw{params['contrastive_weight']}_mom{params['momentum_rate']}"


def save_training_curve(output_dir: Path, run_name: str) -> None:
    """Saves a training curve from a model checkpoint"""
    checkpoints = sorted(
        [d for d in output_dir.glob("checkpoint-*") if d.is_dir()],
        key=lambda x: int(x.name.split("-")[1])
    )
    if not checkpoints:
        return

    state_path = checkpoints[-1] / "trainer_state.json"
    if not state_path.exists():
        return

    with open(state_path) as f:
        history = pd.DataFrame(json.load(f)['log_history'])

    train = history[history['loss'].notna()]
    val = history[history['eval_loss'].notna()]

    if len(train) > 0 and len(val) > 0:
        fig = plot_training_curves(
            title=run_name,
            train_loss=(train['step'].tolist(), train['loss'].tolist()),
            validation_loss=(val['step'].tolist(), val['eval_loss'].tolist()),
            save_path=str(output_dir / "training_curve.png")
        )
        plt.close(fig)



def extract_metrics(output_dir: Path) -> Dict[str, Any]:
    """
    Returns:
        Dict with final_eval_loss and best_eval_loss (if available)
    """
    metrics = {}
    checkpoints = sorted(
        [d for d in output_dir.glob("checkpoint-*") if d.is_dir()],
        key=lambda x: int(x.name.split("-")[1])
    )

    if not checkpoints:
        return metrics

    state_path = checkpoints[-1] / "trainer_state.json"
    if not state_path.exists():
        return metrics

    with open(state_path) as f:
        history = pd.DataFrame(json.load(f)['log_history'])

    eval_losses = history[history['eval_loss'].notna()]['eval_loss']
    if len(eval_losses) > 0:
        metrics['final_eval_loss'] = eval_losses.iloc[-1]
        metrics['best_eval_loss'] = eval_losses.min()

    return metrics


def run_training(
    config: Dict[str, Any],
    fixed_params: Dict[str, Any],
    output_base: Path,
    run_id: int,
    run_label: str,
    train_dataset: Dataset,
    eval_dataset: Dataset,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Run a single training configuration.

    Args:
        config: Hyperparameter configuration to test
        fixed_params: Fixed training parameters
        output_base: Base output directory
        run_id: Run identifier for logging
        run_label: Label for this grid search run
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset

    Returns:
        Tuple of (metrics dict, error string or None)
    """
    from transformers import Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
    from text_summary.contrastive_trainer import ContrastiveTrainer
    from text_summary.losses.contrastive_dataset import ContrastiveLossDataset

    run_name = create_run_name(config)
    output_dir = output_base / run_label / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nRun {run_id}: {run_name}")

    with open(output_dir / "hyperparameters.json", 'w') as f:
        json.dump({**config, **fixed_params}, f, indent=2)

    cleanup_gpu()

    article_col = fixed_params.get('article_column', 'article')
    summary_col = fixed_params.get('summary_column', 'highlights')

    try:
        model = SummarizationTransformer(fixed_params['model_name'])
        model.model.config.output_hidden_states = True

        tokenized_train = ContrastiveLossDataset(
            train_dataset, model.tokenizer,
            fixed_params['max_source_length'], fixed_params['max_target_length'],
            article_column=article_col, summary_column=summary_col,
        )
        tokenized_eval = ContrastiveLossDataset(
            eval_dataset, model.tokenizer,
            fixed_params['max_source_length'], fixed_params['max_target_length'],
            article_column=article_col, summary_column=summary_col,
        )

        lr = config.get('learning_rate', fixed_params['learning_rate'])
        args = Seq2SeqTrainingArguments(
            output_dir=str(output_dir),
            eval_strategy="steps",
            eval_steps=fixed_params['eval_steps'],
            save_strategy="steps",
            save_steps=fixed_params['save_steps'],
            save_total_limit=2,
            learning_rate=lr,
            per_device_train_batch_size=fixed_params['per_device_train_batch_size'],
            per_device_eval_batch_size=fixed_params['per_device_eval_batch_size'],
            gradient_accumulation_steps=fixed_params['gradient_accumulation_steps'],
            num_train_epochs=fixed_params['num_train_epochs'],
            weight_decay=fixed_params['weight_decay'],
            fp16=fixed_params['fp16'],
            logging_steps=fixed_params['logging_steps'],
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            remove_unused_columns=False,
            predict_with_generate=True,
            generation_max_length=fixed_params['max_target_length'],
            report_to="none",
        )

        trainer = ContrastiveTrainer(
            model=model.model,
            args=args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
            processing_class=model.tokenizer,
            data_collator=DataCollatorForSeq2Seq(model.tokenizer, model=model.model),
            hidden_size=model.model.config.d_model,
            temperature=config['temperature'],
            contrastive_weight=config['contrastive_weight'],
            momentum_rate=config['momentum_rate'],
            projection_dim=fixed_params['projection_dim'],
        )

        result = trainer.train()
        trainer.save_model(output_dir / "final_model")

        metrics = {'final_train_loss': result.metrics.get('train_loss')}
        metrics.update(extract_metrics(output_dir))

        with open(output_dir / "metrics_summary.json", 'w') as f:
            json.dump(metrics, f, indent=2)

        save_training_curve(output_dir, run_name)

        print(f"Complete - Train: {metrics.get('final_train_loss', 0):.4f}, Best Val: {metrics.get('best_eval_loss', 0):.4f}")

        if hasattr(trainer, 'online_head'): trainer.online_head.cpu()
        if hasattr(trainer, 'target_head'): trainer.target_head.cpu()
        model.model.cpu()
        del trainer, model, tokenized_train, tokenized_eval
        cleanup_gpu()

        return metrics, None

    except Exception as e:
        # Allow a single run to fail without ruining the whole search
        print(f"Failed: {e}")
        with open(output_dir / "error.json", 'w') as f:
            json.dump({'error': str(e), 'type': type(e).__name__}, f, indent=2)
        cleanup_gpu()
        return {}, str(e)


def run_training_v2(
    config: Dict[str, Any],
    run_id: int,
    fixed_params: Dict[str, Any],
    output_base: Path,
    run_label: str,
    train_dataset: Dataset,
    eval_dataset: Dataset,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Run training with ContrastiveTrainerV2 (fixed gradient flow)."""
    from transformers import Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
    from text_summary.contrastive_trainer_v2 import ContrastiveTrainerV2
    from text_summary.losses.contrastive_dataset import ContrastiveLossDataset

    run_name = create_run_name(config)
    output_dir = output_base / run_label / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nRun {run_id}: {run_name}")

    with open(output_dir / "hyperparameters.json", 'w') as f:
        json.dump({**config, **fixed_params}, f, indent=2)

    cleanup_gpu()

    article_col = fixed_params.get('article_column', 'article')
    summary_col = fixed_params.get('summary_column', 'highlights')

    try:
        model = SummarizationTransformer(fixed_params['model_name'])
        model.model.config.output_hidden_states = True

        tokenized_train = ContrastiveLossDataset(
            train_dataset, model.tokenizer,
            fixed_params['max_source_length'], fixed_params['max_target_length'],
            article_column=article_col, summary_column=summary_col,
        )
        tokenized_eval = ContrastiveLossDataset(
            eval_dataset, model.tokenizer,
            fixed_params['max_source_length'], fixed_params['max_target_length'],
            article_column=article_col, summary_column=summary_col,
        )

        lr = config.get('learning_rate', fixed_params['learning_rate'])
        args = Seq2SeqTrainingArguments(
            output_dir=str(output_dir),
            eval_strategy="steps",
            eval_steps=fixed_params['eval_steps'],
            save_strategy="steps",
            save_steps=fixed_params['save_steps'],
            save_total_limit=2,
            learning_rate=lr,
            per_device_train_batch_size=fixed_params['per_device_train_batch_size'],
            per_device_eval_batch_size=fixed_params['per_device_eval_batch_size'],
            gradient_accumulation_steps=fixed_params['gradient_accumulation_steps'],
            num_train_epochs=fixed_params['num_train_epochs'],
            weight_decay=fixed_params['weight_decay'],
            fp16=fixed_params['fp16'],
            logging_steps=fixed_params['logging_steps'],
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            remove_unused_columns=False,
            predict_with_generate=True,
            generation_max_length=fixed_params['max_target_length'],
            report_to="none",
        )

        trainer = ContrastiveTrainerV2(
            model=model.model,
            args=args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
            processing_class=model.tokenizer,
            data_collator=DataCollatorForSeq2Seq(model.tokenizer, model=model.model),
            hidden_size=model.model.config.d_model,
            temperature=config['temperature'],
            contrastive_weight=config['contrastive_weight'],
            momentum_rate=config['momentum_rate'],
            projection_dim=fixed_params['projection_dim'],
        )

        result = trainer.train()
        trainer.save_model(output_dir / "final_model")

        metrics = {'final_train_loss': result.metrics.get('train_loss')}
        metrics.update(extract_metrics(output_dir))

        with open(output_dir / "metrics_summary.json", 'w') as f:
            json.dump(metrics, f, indent=2)

        save_training_curve(output_dir, run_name)

        print(f"Complete - Train: {metrics.get('final_train_loss', 0):.4f}, Best Val: {metrics.get('best_eval_loss', 0):.4f}")

        if hasattr(trainer, 'online_head'): trainer.online_head.cpu()
        if hasattr(trainer, 'target_head'): trainer.target_head.cpu()
        model.model.cpu()
        del trainer, model, tokenized_train, tokenized_eval
        cleanup_gpu()

        return metrics, None

    except Exception as e:
        print(f"Failed: {e}")
        with open(output_dir / "error.json", 'w') as f:
            json.dump({'error': str(e), 'type': type(e).__name__}, f, indent=2)
        cleanup_gpu()
        return {}, str(e)


def evaluate_rouge(
    model_path: Path,
    test_data: Dataset,
    num_samples: Optional[int] = 100,
    batch_size: int = 8,
    article_column: str = "article",
    summary_column: str = "highlights",
) -> Tuple[Dict[str, float], List[str], List[str]]:
    """
    Returns:
        Tuple of (scores dict, predictions list, references list)
    """
    print(f"Loading: {model_path}")
    model = SummarizationTransformer(str(model_path))
    model.eval()

    data = test_data.select(range(min(num_samples, len(test_data)))) if num_samples else test_data
    articles, references = data[article_column], data[summary_column]

    predictions = []
    for i in range(0, len(articles), batch_size):
        batch = articles[i:i+batch_size]
        summaries = model.summarize(batch, batch_size=batch_size, max_length=128, min_length=30)
        predictions.extend([summaries] if isinstance(summaries, str) else summaries)

    evaluator = RougeEvaluator(rouge_types=["rouge1", "rouge2", "rougeL"], use_aggregator=True)
    scores = evaluator.compute(sources=articles, predictions=predictions, references=references)

    del model
    cleanup_gpu()

    return scores, predictions, list(references)
