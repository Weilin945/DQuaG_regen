# filename: run_gtt_integrated.py
import os
import logging
import time
import pandas as pd
import numpy as np
import torch
import gc
from tqdm import tqdm

from custom_great import WeightedGReaT, FeatureImportanceAnalyzer
from graph_module import AdaptiveGraphConstructor, StructureLearner, GraphNarrator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

ROOT_DIR = "/home/panda3/Research/CT/GNN/GraphNarrator/Data"
OUTPUT_ROOT = os.path.join(os.path.dirname(ROOT_DIR), "gtt_integrated_experiments")

DROP_PERCENTAGE = 0
BATCH_SIZE = 8
EPOCHS = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATASET_META = {
    "parkinsons": {"target": "target"},
    "heart_failure_clinical_records": {"target": "target"},
    "german_credit": {"target": "target"},
    "heart_statlog": {"target": "target"},
    "australian_credit": {"target": "target"},
    "breast_cancer": {"target": "target"},
    "heart_cleveland": {"target": "target"},
    "pima_diabetes": {"target": "target"},
    "mammographic_mass": {"target": "target"},
    "ilpd": {"target": "target"},
}

class EfficiencyMonitor:
    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.max_gpu_mem = 0
    
    def start(self):
        self.start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

    def stop(self):
        self.end_time = time.time()
        if torch.cuda.is_available():
            self.max_gpu_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)
        return self.duration

    @property
    def duration(self):
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0

def get_adaptive_k(df: pd.DataFrame) -> int:
    n_samples = len(df)
    k_log = np.log2(n_samples)
    k_derived = int(np.round(k_log))
    k_final = max(3, min(k_derived, 20))
    logging.info(f"   [Adaptive K] Samples={n_samples}, Log2(N)={k_log:.2f} -> Calculated Max K={k_final}")
    return k_final

def save_combined_report(output_dir, dataset_name, stats):
    report_path = os.path.join(output_dir, "experiment_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"=== GTT Integrated Efficiency Report: {dataset_name} ===\n")
        f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*50 + "\n\n")
        f.write("[1] Feature Selection (Drop Bottom 20%)\n")
        f.write(f"  - Original Features:    {stats['n_original']}\n")
        f.write(f"  - Selected Features:    {stats['n_selected']}\n")
        f.write(f"  - Dropped Count:        {stats['n_dropped']}\n")
        f.write(f"  - Weight Report:        Saved to 'feature_importance_report.csv'\n\n")
        f.write("[2] Graph Structure (GNN)\n")
        f.write(f"  - Nodes (Rows):         {stats['n_rows']}\n")
        f.write(f"  - Adaptive Max K:       {stats['adaptive_k']}\n")
        f.write(f"  - Edges Created:        {stats['n_edges']}\n")
        f.write(f"  - Avg Degree:           {stats['avg_degree']:.2f}\n\n")
        f.write("[3] Training Efficiency\n")
        f.write(f"  - Total Train Time:     {stats['train_time']:.2f} sec\n")
        f.write(f"  - Time per Epoch:       {stats['train_time_per_epoch']:.4f} sec\n")
        f.write(f"  - Max GPU Memory:       {stats['train_max_gpu_mb']:.2f} MB\n\n")
        f.write("[4] Sampling Efficiency\n")
        f.write(f"  - Generated Samples:    {stats['n_generated']}\n")
        f.write(f"  - Total Sample Time:    {stats['sample_time']:.2f} sec\n")
        f.write(f"  - Throughput:           {stats['sample_throughput']:.2f} rows/sec\n")
        f.write(f"  - Max GPU Memory:       {stats['sample_max_gpu_mb']:.2f} MB\n\n")
        f.write("[5] Overall\n")
        f.write(f"  - Total Runtime:        {stats['total_time']:.2f} sec\n")
        f.write("="*50 + "\n")

def run_experiment(dataset_name):
    overall_start = time.time()
    
    # A. 準備資料
    meta = DATASET_META.get(dataset_name)
    if not meta: 
        logging.error(f"[{dataset_name}] Metadata not found.")
        return

    dataset_input_dir = os.path.join(ROOT_DIR, dataset_name)
    train_path = os.path.join(dataset_input_dir, "real_train.csv")
    dataset_output_dir = os.path.join(OUTPUT_ROOT, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)
    
    if not os.path.exists(train_path):
        logging.error(f"[{dataset_name}] 找不到檔案: {train_path}")
        return

    train_data = pd.read_csv(train_path)
    target_col = meta["target"]
    n_original = len(train_data.columns)

    logging.info(f"[{dataset_name}] Loaded Data: {train_data.shape}")

    # Phase 1: Feature Selection
    logging.info(f"[{dataset_name}] Phase 1: Feature Importance Analysis...")
    all_weights = FeatureImportanceAnalyzer.get_importance(train_data, target_col)
    kept_features = FeatureImportanceAnalyzer.select_top_percent(
        all_weights, target_col, drop_percent=DROP_PERCENTAGE
    )
    
    # [OUTPUT 1] feature_importance_report.csv
    weight_data = []
    sorted_features = sorted(all_weights.items(), key=lambda x: x[1], reverse=True)
    for rank, (feat, score) in enumerate(sorted_features, 1):
        status = "Kept" if feat in kept_features else "Dropped"
        if feat == target_col: status = "Target (Fixed)"
        weight_data.append({"Rank": rank, "Feature": feat, "Importance": score, "Status": status})
    
    pd.DataFrame(weight_data).to_csv(os.path.join(dataset_output_dir, "feature_importance_report.csv"), index=False)

    filtered_weights = {k: all_weights[k] for k in kept_features}
    train_data_filtered = train_data[kept_features].copy()
    
    n_selected = len(kept_features)
    n_dropped = n_original - n_selected
    logging.info(f"[{dataset_name}] Features: {n_original} -> {n_selected} (Dropped {n_dropped})")

    # Phase 2: Graph
    adaptive_max_k = get_adaptive_k(train_data_filtered)
    adaptive_min_k = max(2, adaptive_max_k // 3)
    
    graph_constructor = AdaptiveGraphConstructor(
        min_k=adaptive_min_k, 
        max_k=adaptive_max_k, 
        alpha=1.0
    )
    graph_data, _ = graph_constructor.fit_transform(train_data_filtered)
    
    gnn = StructureLearner(num_features=graph_data.num_features)
    narrator = GraphNarrator(gnn, graph_data, train_data_filtered)
    
    logging.info(f"[{dataset_name}] Generating Structural Prompts...")
    prompts = []
    for i in tqdm(range(len(train_data_filtered)), desc="Narrating"):
        p = narrator.generate_prompt(i, top_k=1)
        clean_p = p.replace(" | ", "").strip()
        prompts.append(clean_p)
        
    # Phase 3: Integration & Sorting
    context_col_name = "graph_context"
    train_data_filtered[context_col_name] = prompts
    filtered_weights[context_col_name] = 100.0
    filtered_weights[target_col] = 99.0
    
    sorted_cols = sorted(train_data_filtered.columns, key=lambda x: filtered_weights.get(x, 0.0), reverse=True)
    train_data_filtered = train_data_filtered[sorted_cols]
    
    # [OUTPUT 2] train_with_context_preview.csv
    train_data_filtered.to_csv(os.path.join(dataset_output_dir, "train_with_context_preview.csv"), index=False)

    # Phase 4: Training
    checkpoint_dir = os.path.join(dataset_output_dir, "checkpoint")
    model = WeightedGReaT(llm='distilgpt2', batch_size=BATCH_SIZE, epochs=EPOCHS, experiment_dir=checkpoint_dir)
    
    logging.info(f"[{dataset_name}] Phase 4: Start Weighted Training...")
    train_monitor = EfficiencyMonitor()
    train_monitor.start()
    model.fit(train_data_filtered, feature_weights=filtered_weights, hard_sorting=True)
    logging.info(f"[{dataset_name}] Training Done. Time: {train_monitor.stop():.2f}s")

    # -------------------------------------------------
    # Phase 5: Sampling (Step-by-Step Guided Generation)
    # -------------------------------------------------
    n_synth = len(train_data)
    logging.info(f"[{dataset_name}] Phase 5: Generating {n_synth} samples using Guided Generation...")
    
    seed_contexts = train_data_filtered[context_col_name].sample(n=n_synth, replace=True).tolist()
    
    sample_monitor = EfficiencyMonitor()
    sample_monitor.start()
    
    synthetic_data = model.sample(
        n_samples=n_synth, 
        start_col_dist=seed_contexts, 
        temperature=0.7, 
        device=DEVICE
    )
    sample_time = sample_monitor.stop()

    # -------------------------------------------------
    # Phase 6: Post-processing (Minimal)
    # -------------------------------------------------
    
    # Target 整數化
    if target_col in synthetic_data.columns:
        synthetic_data[target_col] = pd.to_numeric(synthetic_data[target_col], errors='coerce')
        synthetic_data = synthetic_data.dropna(subset=[target_col])
        try:
            synthetic_data[target_col] = synthetic_data[target_col].astype(int)
        except:
            pass

    # 確保欄位順序與訓練集一致
    final_cols = [c for c in train_data_filtered.columns if c != context_col_name]
    existing_cols = [c for c in final_cols if c in synthetic_data.columns]
    synthetic_data = synthetic_data[existing_cols]

    # [OUTPUT 3] synthetic.csv
    save_path = os.path.join(dataset_output_dir, "synthetic.csv")
    synthetic_data.to_csv(save_path, index=False)
    
    cleaned_nan_ratio = synthetic_data.isnull().sum().sum() / (synthetic_data.shape[0] * synthetic_data.shape[1])
    logging.info(f"[{dataset_name}] Final Cleaned Data: {len(synthetic_data)} rows. NaN Ratio: {cleaned_nan_ratio:.2%}")

    # Phase 7: Reporting
    overall_time = time.time() - overall_start
    n_edges = graph_constructor.last_edge_count if hasattr(graph_constructor, 'last_edge_count') else 0
    avg_degree = n_edges / len(train_data) if len(train_data) > 0 else 0

    stats = {
        'n_original': n_original, 'n_selected': n_selected, 'n_dropped': n_dropped,
        'n_rows': len(train_data), 'adaptive_k': adaptive_max_k, 'n_edges': n_edges, 'avg_degree': avg_degree,
        'train_time': train_monitor.duration, 'train_time_per_epoch': train_monitor.duration/EPOCHS, 'train_max_gpu_mb': train_monitor.max_gpu_mem,
        'n_generated': n_synth, 'sample_time': sample_time, 'sample_throughput': n_synth/sample_time if sample_time>0 else 0, 'sample_max_gpu_mb': sample_monitor.max_gpu_mem,
        'total_time': overall_time
    }
    
    save_combined_report(dataset_output_dir, dataset_name, stats)
    
    del model
    gc.collect()
    torch.cuda.empty_cache()
    logging.info(f"[{dataset_name}] Experiment Complete. Memory Cleaned.")

if __name__ == "__main__":
    TARGET_DATASETS = [
    
    "parkinsons", 
    "breast_cancer", 
    
    "heart_cleveland", 
    "pima_diabetes", 

    "mammographic_mass", 
    "ilpd", 

    "heart_failure_clinical_records", 
    "german_credit", 

    "heart_statlog", 
    "australian_credit"
]
    
    print(f"Starting Integrated GTT Experiment (Drop {DROP_PERCENTAGE*100}% + Adaptive K)...")
    
    for ds_name in TARGET_DATASETS:
        try:
            print(f"\n{'='*50}\nProcessing: {ds_name}\n{'='*50}")
            run_experiment(ds_name)
        except Exception as e:
            logging.error(f"Critical Failure in {ds_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
            continue