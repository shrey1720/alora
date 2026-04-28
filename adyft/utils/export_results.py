import sqlite3
import csv
import json
from pathlib import Path

def export_to_csv(db_path="adyft.db", output_csv="experiment_results.csv"):
    """
    Reads the Adyft SQLite database and exports all run and best-trial 
    data into a single CSV for research analysis.
    
    Now automatically merges Scientific Benchmark results (ROUGE, BLEU, etc.)
    if they exist for the run.
    """
    if not Path(db_path).exists():
        print(f"Error: Database {db_path} not found.")
        return

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Query to join runs with their best trials
    query = """
    SELECT 
        r.id as run_id,
        r.model_name,
        r.dataset_path,
        r.strategy,
        r.max_trials,
        r.status as run_status,
        r.output_path,
        r.created_at,
        t.trial_number as best_trial_num,
        t.rank,
        t.alpha,
        t.learning_rate,
        t.batch_size,
        t.epochs,
        t.val_loss,
        t.perplexity,
        t.score,
        t.runtime_seconds,
        t.peak_memory_gb,
        t.tokens_per_second
    FROM runs r
    LEFT JOIN trials t ON r.id = t.run_id AND r.best_trial_id = t.trial_number
    ORDER BY r.created_at DESC
    """

    try:
        cursor.execute(query)
        rows = cursor.fetchall()

        if not rows:
            print("No data found in database.")
            return

        # Prepare to merge benchmark data
        final_data = []
        scientific_keys = ["avg_rouge_l", "avg_bleu", "avg_semantic_sim", "avg_tps_benchmark"]
        
        for row in rows:
            row_dict = dict(row)
            run_id = row_dict["run_id"]
            output_path = row_dict.get("output_path")
            
            # Initialize scientific keys
            for sk in scientific_keys:
                row_dict[sk] = None
            
            # Look for benchmark.json in output directory
            if output_path:
                bench_path = Path(output_path) / "benchmark.json"
                if bench_path.exists():
                    try:
                        with open(bench_path) as f:
                            bench = json.load(f)
                        row_dict["avg_rouge_l"] = bench.get("avg_rouge_l")
                        row_dict["avg_bleu"] = bench.get("avg_bleu")
                        row_dict["avg_semantic_sim"] = bench.get("avg_semantic_sim")
                        row_dict["avg_tps_benchmark"] = bench.get("avg_tps")
                    except Exception:
                        pass
            
            final_data.append(row_dict)

        if not final_data:
            print("No data to export.")
            return

        # Get header from the first dictionary (which now includes scientific keys)
        keys = final_data[0].keys()
        
        with open(output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for data in final_data:
                writer.writerow(data)
        
        print(f"✅ Success! Exported {len(final_data)} runs with merged scientific metrics to {output_csv}")
    
    except Exception as e:
        print(f"❌ Export failed: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    export_to_csv()

