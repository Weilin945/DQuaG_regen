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
# Module 0: 自定義 Dataset (支援硬排序)
# -----------------------------------------------------------------------------
class WeightedGReaTDataset(GReaTDataset):
    def set_feature_weights(self, weights):
        self.feature_weights = weights

    def set_hard_sorting(self, hard_sorting):
        self.hard_sorting = hard_sorting

    def __getitem__(self, idx):
        return super().__getitem__(idx)

# [Monkey Patching] 動態修正 GReaTDataset 的行為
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
        model = RandomForestClassifier(n_jobs=-1) if is_cls else RandomForestRegressor(n_jobs=-1)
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
# Module 2: WeightedGReaT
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

    def _robust_convert_to_dataframe(self, generated_texts):
        rows = []
        # [Regex] 支援 ' is ', '=', ':'
        pattern = re.compile(r'([a-zA-Z0-9_:()]+)\s*(?:is|=|:)\s*([^,]+)')
        
        for i, text in enumerate(generated_texts):
            row = {}
            
            # 因為 sample 已經移除了 Context，這裡不需要再 split " | "
            data_part = text
            
            matches = pattern.findall(data_part)
            found_keys = set()
            
            for k, v in matches:
                k = k.strip()
                v = v.strip()
                found_keys.add(k)
                
                v_clean = v.replace('"', '').replace("'", "").rstrip(',')
                
                if hasattr(self, 'valid_columns') and k in self.valid_columns:
                    try:
                        if v_clean.lower() == 'nan':
                            row[k] = np.nan
                        else:
                            try:
                                row[k] = float(v_clean)
                            except ValueError:
                                row[k] = v_clean
                    except:
                        row[k] = v_clean
            
            # [Research Debug] 只印出真的失敗的案例，且只印出資料部分
            if "target" not in found_keys:
                print(f"\n[⚠️ Parse Fail at {i}] Raw Content: {data_part.strip()[:150]}...")
            
            rows.append(row)
            
        return pd.DataFrame(rows)

    def sample(self, n_samples, start_col="", start_col_dist=None, temperature=0.7, k=100, max_length=1024, device="cuda"):
        self.model.eval()
        self.model.to(device)
        generated_data = []
        
        if start_col_dist is not None:
            if len(start_col_dist) != n_samples:
                start_col_dist = (start_col_dist * (n_samples // len(start_col_dist) + 1))[:n_samples]
            prompts = start_col_dist
        else:
            prompts = [start_col] * n_samples

        batch_size = self.batch_size
        with torch.no_grad():
            for i in tqdm(range(0, n_samples, batch_size), desc="Generating"):
                batch_prompts = prompts[i : i + batch_size]
                inputs = self.tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True).to(device)
                
                # 記錄 Input 長度，用於稍後切除
                input_len = inputs["input_ids"].shape[1]

                output_sequences = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_length=max_length,
                    do_sample=True,
                    temperature=temperature,
                    top_k=k,
                    pad_token_id=self.tokenizer.eos_token_id 
                )
                
                # [Optimization] 
                # 1. 切片：只保留新生成的 tokens (去除 Context)
                # 2. 補頭：因為 "target is " 在 Prompt 尾端被切掉了，手動補回來給 Regex 用
                new_tokens = output_sequences[:, input_len:]
                new_texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                
                # 補回關鍵字，確保解析器能抓到 Target
                processed_texts = [f"target is {text}" for text in new_texts]
                
                generated_data.extend(processed_texts)

        return self._robust_convert_to_dataframe(generated_data)