# filename: custom_great.py
import logging
import torch
import numpy as np
import pandas as pd
import random
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import OrdinalEncoder
from transformers import TrainingArguments
import re 

# 引用 GReaT 基礎組件
try:
    from be_great_ThresHold_hard import GReaT
    from be_great_ThresHold_hard.great_dataset import GReaTDataset, GReaTDataCollator
    from be_great_ThresHold_hard.great_trainer import GReaTTrainer
    from be_great_ThresHold_hard.great_utils import _array_to_dataframe
    from be_great_ThresHold_hard.great import RandomConditionalColumnCallback
except ImportError:
    from be_great import GReaT
    from be_great.great_dataset import GReaTDataset, GReaTDataCollator
    from be_great.great_trainer import GReaTTrainer
    from be_great.great_utils import _array_to_dataframe
    try:
        from be_great.great import RandomConditionalColumnCallback
    except ImportError:
        RandomConditionalColumnCallback = None

# -----------------------------------------------------------------------------
# Module 0: 自定義 Dataset
# -----------------------------------------------------------------------------
class WeightedGReaTDataset(GReaTDataset):
    def set_feature_weights(self, weights):
        self.feature_weights = weights

    def set_hard_sorting(self, hard_sorting):
        self.hard_sorting = hard_sorting

    def __getitem__(self, idx):
        return super().__getitem__(idx)

def _weighted_get_shuffled_order(self, columns, weights=None):
    if hasattr(self, 'hard_sorting') and self.hard_sorting and weights:
        return sorted(columns, key=lambda x: weights.get(x, 0.0), reverse=True)
    if weights:
        pass
    return random.sample(columns, len(columns))

GReaTDataset._get_shuffled_order = _weighted_get_shuffled_order

# -----------------------------------------------------------------------------
# Module 1: 特徵重要性分析器
# -----------------------------------------------------------------------------
class FeatureImportanceAnalyzer:
    @staticmethod
    def get_importance(df: pd.DataFrame, target_col: str) -> dict:
        logging.info(f"   [Analyzer] Calculating feature importance for target: '{target_col}'")
        if target_col not in df.columns:
            return {col: 1.0 for col in df.columns}
        
        df_encoded = df.copy()
        enc = OrdinalEncoder()
        cat_cols = df_encoded.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols) > 0:
            df_encoded[cat_cols] = enc.fit_transform(df_encoded[cat_cols].astype(str))
        
        df_encoded = df_encoded.fillna(df_encoded.median(numeric_only=True))
        
        X = df_encoded.drop(columns=[target_col])
        y = df_encoded[target_col]
        
        is_cls = (df[target_col].nunique() < 50) or (df[target_col].dtype == 'object')
        
        # 固定 random_state=42 確保排序一致
        if is_cls:
            model = RandomForestClassifier(n_jobs=-1, random_state=42)
        else:
            model = RandomForestRegressor(n_jobs=-1, random_state=42)
            
        model.fit(X, y)
        importances = model.feature_importances_
        weights = dict(zip(X.columns, importances))
        weights[target_col] = 10.0 
        return weights

    @staticmethod
    def select_top_percent(weights: dict, target_col: str, drop_percent: float = 0.20) -> list:
        features = [f for f in weights.keys() if f != target_col]
        sorted_features = sorted(features, key=lambda k: weights[k])
        n_drop = int(len(features) * drop_percent)
        kept = sorted_features[n_drop:] + [target_col]
        logging.info(f"   [Analyzer] Dropped {n_drop} features.")
        return kept

# -----------------------------------------------------------------------------
# Module 2: WeightedGReaT (Guided Generation Version)
# -----------------------------------------------------------------------------
class WeightedGReaT(GReaT):
    def fit(self, data, column_names=None, conditional_col=None, resume_from_checkpoint=False, 
            random_conditional_col=True, feature_weights=None, hard_sorting=False):
        
        df = _array_to_dataframe(data, columns=column_names)
        self._update_column_information(df)
        self._update_conditional_information(df, conditional_col)
        self.valid_columns = set(df.columns)

        logging.info("   [WeightedGReaT] Creating dataset...")
        great_ds = GReaTDataset.from_pandas(df)
        great_ds.set_tokenizer(self.tokenizer, self.float_precision)
        
        if feature_weights:
            logging.info("   [WeightedGReaT] Injecting weights...")
            great_ds.feature_weights = feature_weights 
            great_ds.hard_sorting = hard_sorting       
            if hard_sorting:
                 logging.info("   [WeightedGReaT] !!! HARD SORTING ENABLED !!!")

        # 儲存欄位順序模板
        if feature_weights and hard_sorting:
             sorted_cols = sorted(df.columns, key=lambda x: feature_weights.get(x, 0.0), reverse=True)
             self.columns_order = [c for c in sorted_cols if c != 'graph_context']
        else:
             self.columns_order = [c for c in df.columns if c != 'graph_context']
        
        logging.info(f"   [WeightedGReaT] Columns template saved: {self.columns_order}")

        training_args = TrainingArguments(
            self.experiment_dir,
            num_train_epochs=self.epochs,
            per_device_train_batch_size=self.batch_size,
            **self.train_hyperparameters,
        )
        
        callbacks = []
        if random_conditional_col and RandomConditionalColumnCallback:
            callbacks.append(RandomConditionalColumnCallback(self, df))
        
        great_trainer = GReaTTrainer(
            self.model,
            training_args,
            train_dataset=great_ds,
            tokenizer=self.tokenizer,
            data_collator=GReaTDataCollator(self.tokenizer),
            callbacks=callbacks,
        )

        logging.info("   [WeightedGReaT] Starting training loop...")
        great_trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        return great_trainer

    def sample(self, n_samples, start_col="", start_col_dist=None, temperature=0.7, k=100, max_length=1024, device="cuda"):
        """
        [Step-by-Step Guided Generation]
        強制引導模式：系統提供 Key，模型只生成 Value。
        徹底消除格式錯誤與空值。
        """
        self.model.eval()
        self.model.to(device)
        
        if start_col_dist is not None:
            if len(start_col_dist) != n_samples:
                start_col_dist = (start_col_dist * (n_samples // len(start_col_dist) + 1))[:n_samples]
            current_prompts = start_col_dist
        else:
            current_prompts = [start_col] * n_samples

        final_data = [{} for _ in range(n_samples)]
        
        if not hasattr(self, 'columns_order'):
            print("[Warning] No columns_order found. Using valid_columns.")
            self.columns_order = list(self.valid_columns)
            if 'graph_context' in self.columns_order: self.columns_order.remove('graph_context')

        logging.info(f"   [Guided Gen] Starting column-by-column generation for {len(self.columns_order)} columns...")

        batch_size = self.batch_size
        
        for col_index, col_name in enumerate(self.columns_order):
            for i in tqdm(range(0, n_samples, batch_size), desc=f"Generating {col_name}", leave=False):
                batch_indices = range(i, min(i + batch_size, n_samples))
                batch_prompts = [current_prompts[idx] for idx in batch_indices]
                
                input_texts = []
                for text in batch_prompts:
                    clean_text = text.strip()
                    if col_index == 0:
                        if clean_text.endswith("|"):
                            prefix = f"{clean_text} {col_name} is"
                        else:
                            prefix = f"{clean_text} | {col_name} is"
                    else:
                        prefix = f"{clean_text}, {col_name} is"
                    input_texts.append(prefix)

                inputs = self.tokenizer(input_texts, return_tensors="pt", padding=True, truncation=True).to(device)
                input_len = inputs["input_ids"].shape[1]
                
                with torch.no_grad():
                    output_sequences = self.model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        max_new_tokens=10, 
                        do_sample=True,
                        temperature=temperature,
                        top_k=k,
                        pad_token_id=self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.encode(",")[0] 
                    )
                
                new_tokens = output_sequences[:, input_len:]
                new_vals = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                
                for local_idx, val_raw in enumerate(new_vals):
                    global_idx = batch_indices[local_idx]
                    
                    if "," in val_raw:
                        val_clean = val_raw.split(",")[0].strip()
                    else:
                        val_clean = val_raw.strip()
                    
                    final_data[global_idx][col_name] = val_clean
                    current_prompts[global_idx] = f"{input_texts[local_idx]} {val_clean}"

        df_result = pd.DataFrame(final_data)
        for col in df_result.columns:
            df_result[col] = pd.to_numeric(df_result[col], errors='ignore')
            
        return df_result