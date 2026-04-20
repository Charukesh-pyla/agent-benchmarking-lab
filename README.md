# AI Agent Benchmarking Lab

A modular, end-to-end benchmarking system comparing Simple RAG vs. Agentic RAG architectures.

## Overview
This system evaluates two AI architectures on a dataset of QA pairs (using SQuAD via HuggingFace `datasets`).
1. **Simple RAG**: Retrieve documents -> Generate Answer.
2. **Agentic RAG**: ReAct-style loop (Reason -> Retrieve -> Answer).

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment**
   Copy `.env.example` to `.env` and fill in your API keys.
   ```bash
   cp .env.example .env
   ```
   Provide your Gemini API key (or OpenAI/Anthropic keys depending on your model choice in `src/config.py`).
   
   Example:
   ```env
   GEMINI_API_KEY=your_actual_key
   DEFAULT_LLM_MODEL=gemini/gemini-1.5-pro
   JUDGE_LLM_MODEL=gemini/gemini-1.5-pro
   ```

## Usage

Run the main pipeline:
```bash
python main.py
```

### What happens?
1. **Ingestion**: Loads QA samples from the HuggingFace `squad` dataset.
2. **Indexing**: Embeds the context documents using `sentence-transformers` and creates a FAISS vector index.
3. **Execution**: Both `Simple_RAG` and `Agentic_RAG` agents run over all queries.
4. **Evaluation**:
   - **Lexical**: Exact Match (EM) and Similarity scores.
   - **LLM Judge**: Evaluates Correctness, Completeness, and Reasoning Quality (1-5 scale).
   - **Latency**: Measures time taken per query.
5. **Output**: Results are stored in the `output/` directory (CSV files and Matplotlib charts).

## Outputs
- `output/benchmark_results.csv`: Detailed results for every query.
- `output/summary.csv`: Aggregated means for both agents.
- `output/failure_analysis.csv`: Examples of queries where the agents performed poorly (correctness < 3).
- `output/*.png`: Visualizations of latency and evaluation metrics.
