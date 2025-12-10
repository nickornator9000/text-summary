"""Utilities for training overview and model comparison."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
from datasets import load_dataset, Dataset

from text_summary.SummarizationTransformer import SummarizationTransformer
from text_summary.evaluation.RougeEvaluator import RougeEvaluator
from text_summary.evaluation.FaithfulnessEvaluator import FaithfulnessEvaluator


DATASETS = {
    "dailymail": {
        "name": "abisee/cnn_dailymail",
        "config": "3.0.0",
        "article_col": "article",
        "summary_col": "highlights",
    },
    "arxiv": {
        "name": "ccdv/arxiv-summarization",
        "config": None,
        "article_col": "article",
        "summary_col": "abstract",
    },
}


def load_test_data(dataset_key: str, n_samples: int = 100) -> Tuple[List[str], List[str]]:
    cfg = DATASETS[dataset_key]
    if cfg["config"]:
        ds = load_dataset(cfg["name"], cfg["config"])
    else:
        ds = load_dataset(cfg["name"])
    
    test = ds["test"].select(range(min(n_samples, len(ds["test"]))))
    return test[cfg["article_col"]], test[cfg["summary_col"]]


def evaluate_model(
    model: SummarizationTransformer,
    articles: List[str],
    references: List[str],
    rouge_eval: RougeEvaluator,
    faith_eval: FaithfulnessEvaluator,
) -> Tuple[Dict[str, float], List[str]]:
    preds = model.summarize(articles, batch_size=8, max_length=128, min_length=30)
    
    rouge = rouge_eval.compute(sources=articles, predictions=preds, references=references)
    faith = faith_eval.compute(articles, preds, references=None)
    
    scores = {
        "R1": rouge["rouge1"],
        "R2": rouge["rouge2"],
        "RL": rouge["rougeL"],
        "Faith": faith["mean_faithfulness"],
    }
    return scores, preds


def print_scores(name: str, scores: Dict[str, float]) -> None:
    print(f"{name}: R1={scores['R1']:.3f} R2={scores['R2']:.3f} RL={scores['RL']:.3f} Faith={scores['Faith']:.3f}")


def print_example(article: str, reference: str, prediction: str, max_article_len: int = 1000) -> None:
    print(f"\nSOURCE:\n")
    print(article[:max_article_len] + "..." if len(article) > max_article_len else article)
    
    print(f"\nREFERENCE:\n")
    print(reference)
    
    print(f"\nGENERATED:\n")
    print(prediction)


def compare_models(
    models: Dict[str, SummarizationTransformer],
    dataset_key: str,
    rouge_eval: RougeEvaluator,
    faith_eval: FaithfulnessEvaluator,
    n_samples: int = 100,
    example_idx: int = 0,
) -> Dict[str, Dict[str, float]]:
    articles, references = load_test_data(dataset_key, n_samples)
    
    print(f"\n{dataset_key.upper()} ({n_samples} samples)")
    
    all_scores = {}
    all_preds = {}
    
    for name, model in models.items():
        scores, preds = evaluate_model(model, articles, references, rouge_eval, faith_eval)
        print_scores(name, scores)
        all_scores[name] = scores
        all_preds[name] = preds
    
    print(f"\n--- Example {example_idx} ---")
    print_example(articles[example_idx], references[example_idx], "")
    
    for name, preds in all_preds.items():
        print(f"\n[{name}]: {preds[example_idx]}")
    
    return all_scores
