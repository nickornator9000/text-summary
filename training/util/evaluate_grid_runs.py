import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import torch
from datasets import load_dataset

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


def load_test_data(dataset_key: str, n_samples: int = 100):
    cfg = DATASETS[dataset_key]
    if cfg["config"]:
        ds = load_dataset(cfg["name"], cfg["config"])
    else:
        ds = load_dataset(cfg["name"])
    
    test = ds["test"].select(range(min(n_samples, len(ds["test"]))))
    return test[cfg["article_col"]], test[cfg["summary_col"]]


def evaluate_single_model(
    model_path: Path,
    articles: List[str],
    references: List[str],
    rouge_eval: RougeEvaluator,
    faith_eval: FaithfulnessEvaluator,
) -> Dict[str, float]:
    model = SummarizationTransformer(str(model_path))
    model.eval()
    
    preds = model.summarize(articles, batch_size=8, max_length=128, min_length=30)
    
    rouge = rouge_eval.compute(sources=articles, predictions=preds, references=references)
    faith = faith_eval.compute(articles, preds, references=None)

    model.model.cpu()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return {
        "rouge1": rouge["rouge1"],
        "rouge2": rouge["rouge2"],
        "rougeL": rouge["rougeL"],
        "faithfulness": faith["mean_faithfulness"],
    }


def evaluate_grid_runs(
    run_label: str,
    dataset_key: str,
    grid_search_base: Path,
    n_samples: int = 100,
    faith_model_path: str = "../summac_conv_vitc_sent_perc_e.bin",
) -> pd.DataFrame:
    run_dir = grid_search_base / run_label
    csv_path = run_dir / "grid_search_results.csv"
    
    if not csv_path.exists():
        raise FileNotFoundError(f"No results CSV at {csv_path}")

    df = pd.read_csv(csv_path)

    print(f"Loading {dataset_key} test data ({n_samples} samples)...")
    articles, references = load_test_data(dataset_key, n_samples)

    rouge_eval = RougeEvaluator(rouge_types=["rouge1", "rouge2", "rougeL"], use_aggregator=True)
    faith_eval = FaithfulnessEvaluator(start_file=faith_model_path)

    results = []
    for _, row in df.iterrows():
        model_path = run_dir / row["run_name"] / "final_model"
        
        print(f"Evaluating {row['run_name']}...")
        scores = evaluate_single_model(model_path, articles, references, rouge_eval, faith_eval)
        
        results.append({
            "run_name": row["run_name"],
            "temperature": row["temperature"],
            "contrastive_weight": row["contrastive_weight"],
            "momentum_rate": row["momentum_rate"],
            "best_eval_loss": row["best_eval_loss"],
            **scores,
        })
    
    results_df = pd.DataFrame(results)

    output_path = run_dir / "rouge_faith_results.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")
    
    return results_df


def load_evaluation_results(run_label: str, grid_search_base: Path) -> Optional[pd.DataFrame]:
    path = grid_search_base / run_label / "rouge_faith_results.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def print_rankings(df: pd.DataFrame, top_n: int = 5) -> None:
    print("\n" + "-" * 50)
    print(f"TOP {top_n} BY ROUGE-1:")
    print(df.nlargest(top_n, "rouge1")[["run_name", "rouge1", "rouge2", "rougeL", "faithfulness"]].to_string(index=False))
    
    print("\n" + "-" * 50)
    print(f"TOP {top_n} BY ROUGE-L:")
    print(df.nlargest(top_n, "rougeL")[["run_name", "rouge1", "rouge2", "rougeL", "faithfulness"]].to_string(index=False))
    
    print("\n" + "-" * 50)
    print(f"TOP {top_n} BY FAITHFULNESS:")
    print(df.nlargest(top_n, "faithfulness")[["run_name", "rouge1", "rouge2", "rougeL", "faithfulness"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate grid search runs")
    parser.add_argument("run_label", help="Grid search run label (e.g., dailymail_v2)")
    parser.add_argument("dataset", choices=["dailymail", "arxiv"], help="Dataset to evaluate on")
    parser.add_argument("--n-samples", type=int, default=100, help="Number of test samples")
    parser.add_argument("--base-dir", type=Path, default=Path("grid_search_results"), help="Grid search base directory")
    
    args = parser.parse_args()
    
    results = evaluate_grid_runs(
        run_label=args.run_label,
        dataset_key=args.dataset,
        grid_search_base=args.base_dir,
        n_samples=args.n_samples,
    )
    
    print_rankings(results)
