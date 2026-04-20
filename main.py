import time
import pandas as pd
from tqdm import tqdm
from src.config import Config
from src.utils.logger import logger
from src.dataset.loader import DataLoader
from src.retrieval.vector_db import VectorDB
from src.llm.provider import LiteLLMProvider
from src.agents.simple_rag import SimpleRAGAgent
from src.agents.agentic_rag import AgenticRAGAgent
from src.evaluation.metrics import exact_match, similarity_score
from src.evaluation.llm_judge import LLMJudge
from src.utils.visualization import plot_comparison

def main():
    logger.info("Starting AI Agent Benchmarking Pipeline...")
    
    # 1. Setup Providers and Databases
    llm_model = LiteLLMProvider(model_name=Config.DEFAULT_LLM_MODEL)
    judge_model = LiteLLMProvider(model_name=Config.JUDGE_LLM_MODEL, temperature=0.0)
    
    vector_db = VectorDB()
    
    # 2. Load Dataset and Build Index
    data_loader = DataLoader(num_samples=Config.NUM_QUERIES)
    qa_items = data_loader.load_data()
    
    corpus = data_loader.get_corpus(qa_items)
    vector_db.build_index(corpus)
    
    # 3. Initialize Agents & Judge
    simple_agent = SimpleRAGAgent(llm=llm_model, vector_db=vector_db)
    agentic_agent = AgenticRAGAgent(llm=llm_model, vector_db=vector_db)
    llm_judge = LLMJudge(llm=judge_model)
    
    agents = {
        "Simple_RAG": simple_agent,
        "Agentic_RAG": agentic_agent
    }
    
    # 4. Run Benchmark
    results = []
    
    for agent_name, agent in agents.items():
        logger.info(f"Running evaluation for {agent_name}...")
        
        for item in tqdm(qa_items, desc=f"Evaluating {agent_name}"):
            start_time = time.time()
            
            # Run Agent
            response_dict = agent.run(item.question)
            end_time = time.time()
            latency = end_time - start_time
            
            generated_answer = response_dict.get("answer", "")
            
            # Evaluate - Lexical
            em = exact_match(generated_answer, item.answers[0] if isinstance(item.answers, list) else item.answers)
            sim = similarity_score(generated_answer, item.answers[0] if isinstance(item.answers, list) else item.answers)
            
            # Evaluate - LLM Judge
            judge_res = llm_judge.evaluate(
                question=item.question,
                ground_truth=item.answers[0] if isinstance(item.answers, list) else item.answers,
                generated_answer=generated_answer
            )
            
            results.append({
                "query_id": item.id,
                "agent_type": agent_name,
                "question": item.question,
                "ground_truth": item.answers,
                "generated_answer": generated_answer,
                "latency": latency,
                "em_score": em,
                "sim_score": sim,
                "correctness": judge_res["correctness"],
                "completeness": judge_res["completeness"],
                "reasoning_quality": judge_res["reasoning_quality"],
                "judge_explanation": judge_res["explanation"],
                "reasoning_steps": str(response_dict.get("reasoning_steps", []))
            })

    # 5. Save Results
    df = pd.DataFrame(results)
    csv_path = Config.OUTPUT_DIR / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Results saved to {csv_path}")
    
    # 6. Visualization & Summary
    plot_comparison(df)
    
    # Generate Summary Stats
    summary = df.groupby("agent_type")[["latency", "em_score", "sim_score", "correctness", "completeness", "reasoning_quality"]].mean()
    summary_path = Config.OUTPUT_DIR / "summary.csv"
    summary.to_csv(summary_path)
    logger.info(f"Summary stats saved to {summary_path}")
    
    # Extract Failure Analysis Examples (Correctness < 3)
    failures = df[df["correctness"] < 3].sort_values("correctness").head(10)
    failures_path = Config.OUTPUT_DIR / "failure_analysis.csv"
    failures.to_csv(failures_path, index=False)
    logger.info(f"Failure analysis examples saved to {failures_path}")
    
    logger.info("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
