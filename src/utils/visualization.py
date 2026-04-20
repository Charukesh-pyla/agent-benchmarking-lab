import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from src.config import Config
from src.utils.logger import logger

def plot_comparison(results_df: pd.DataFrame, output_dir: Path = Config.OUTPUT_DIR):
    """Generates comparison charts between agents."""
    
    logger.info("Generating visualizations...")
    
    # Calculate means
    means = results_df.groupby("agent_type")[["latency", "em_score", "sim_score", "correctness", "completeness", "reasoning_quality"]].mean()
    
    # Plot 1: Latency
    plt.figure(figsize=(8, 6))
    means["latency"].plot(kind="bar", color=["skyblue", "lightcoral"])
    plt.title("Average Latency per Query (seconds)")
    plt.ylabel("Latency (s)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_dir / "latency_comparison.png")
    plt.close()
    
    # Plot 2: Exact Match & Similarity
    plt.figure(figsize=(10, 6))
    means[["em_score", "sim_score"]].plot(kind="bar", colormap="viridis")
    plt.title("Lexical Metrics (Exact Match & Similarity)")
    plt.ylabel("Score (0-1)")
    plt.xticks(rotation=0)
    plt.legend(["Exact Match", "Similarity"])
    plt.tight_layout()
    plt.savefig(output_dir / "lexical_metrics.png")
    plt.close()
    
    # Plot 3: LLM Judge Scores
    plt.figure(figsize=(10, 6))
    means[["correctness", "completeness", "reasoning_quality"]].plot(kind="bar", colormap="plasma")
    plt.title("LLM Judge Scores (1-5 Scale)")
    plt.ylabel("Score")
    plt.ylim(0, 5.5)
    plt.xticks(rotation=0)
    plt.legend(["Correctness", "Completeness", "Reasoning"])
    plt.tight_layout()
    plt.savefig(output_dir / "llm_judge_scores.png")
    plt.close()
    
    logger.info(f"Visualizations saved to {output_dir}")
