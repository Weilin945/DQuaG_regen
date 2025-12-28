# filename: custom_great.py
import logging
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import OrdinalEncoder
from transformers import TrainingArguments

# 引用 GReaT 原始套件
from be_great import GReaT
from be_great.great_dataset import GReaTDataset, GReaTDataCollator
from be_great.great_trainer import GReaTTrainer
from be_great.great_utils import _array_to_dataframe

# 嘗試引用 Callback
try:
    from be_great.great import RandomConditionalColumnCallback
except ImportError:
    RandomConditionalColumnCallback = None

class FeatureImportanceAnalyzer:
    """智囊團：負責分析資料並計算特徵重要性"""
    
    @staticmethod
    def get_importance(df: pd.DataFrame, target_col: str) -> dict:
        logging.info(f"   [Analyzer] Calculating feature importance for target: '{target_col}'")
        df_encoded = df.copy()
        
        # 1. 簡單預處理
        enc = OrdinalEncoder()
        cat_cols = df_encoded.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols) > 0:
            df_encoded[cat_cols] = enc.fit_transform(df_encoded[cat_cols].astype(str))
        
        df_encoded = df_encoded.fillna(df_encoded.median(numeric_only=True))
        for col in cat_cols:
            df_encoded[col] = df_encoded[col].fillna(df_encoded[col].mode()[0])

        X = df_encoded.drop(columns=[target_col])
        y = df_encoded[target_col]

        # 2. 模型選擇
        is_classification = (df[target_col].nunique() < 50) or (df[target_col].dtype == 'object')
        
        if is_classification:
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        else:
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            
        model.fit(X, y)
        
        # 3. 權重計算
        importances = model.feature_importances_
        feature_names = X.columns
        weights = dict(zip(feature_names, importances))
        
        # 強制設定 Target 為最高權重 (確保不被刪除)
        weights[target_col] = 1.0 
        
        return weights

    @staticmethod
    def select_top_percent(weights: dict, target_col: str, drop_percent: float = 0.20) -> list:
        """
        邏輯：保留前 (1 - drop_percent) 的特徵，但永遠保留 target_col。
        例如 drop_percent=0.2 表示刪除最弱的 20% 特徵。
        """
        # 1. 排除 target 進行排序
        features = [f for f in weights.keys() if f != target_col]
        
        # 由小到大排序 (弱 -> 強)
        sorted_features = sorted(features, key=lambda k: weights[k])
        
        # 計算要刪除的數量
        n_drop = int(len(features) * drop_percent)
        
        # 取得要保留的特徵 (去掉前 n_drop 個，加上 target)
        kept_features = sorted_features[n_drop:] + [target_col]
        
        dropped_features = sorted_features[:n_drop]
        logging.info(f"   [Analyzer] Dropping bottom {drop_percent*100:.0f}% features ({n_drop} features): {dropped_features}")
        
        return kept_features

class WeightedGReaT(GReaT):
    """執行者：支援加權排序、硬排序與 Context-Guided 生成的 GReaT 模型"""
    
    def fit(self, data, column_names=None, conditional_col=None, resume_from_checkpoint=False, 
            random_conditional_col=True, feature_weights=None, hard_sorting=False):
        """
        覆蓋 fit 方法，加入 hard_sorting 參數
        """
        df = _array_to_dataframe(data, columns=column_names)
        self._update_column_information(df)
        self._update_conditional_information(df, conditional_col)

        logging.info("   [WeightedGReaT] Creating dataset...")
        great_ds = GReaTDataset.from_pandas(df)
        great_ds.set_tokenizer(self.tokenizer, self.float_precision)
        
        # 設定權重與排序模式
        if feature_weights:
            logging.info("   [WeightedGReaT] Injecting feature importance weights...")
            if hasattr(great_ds, 'set_feature_weights'):
                great_ds.set_feature_weights(feature_weights)
                
                # 設定硬排序
                if hard_sorting:
                    logging.info("   [WeightedGReaT] !!! Enabling HARD SORTING (Deterministic Order) !!!")
                    if hasattr(great_ds, 'set_hard_sorting'):
                        great_ds.set_hard_sorting(True)
                else:
                    logging.info("   [WeightedGReaT] Using Soft Weighted Permutation (Default)")
            else:
                logging.warning("   [Warning] GReaTDataset missing 'set_feature_weights'. Using random order.")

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
        [關鍵修改] 支援 Batch Prompting (start_col_dist)。
        這是為了讓 GNN 的 Context 能一對一地引導每一筆資料的生成。
        
        Args:
            n_samples: 生成總數
            start_col: 單一起始字串 (舊邏輯)
            start_col_dist: List[str]，長度需等於 n_samples (GTT 邏輯)
        """
        self.model.eval()
        self.model.to(device)
        
        generated_data = []
        
        # 決定 Prompts 來源
        if start_col_dist is not None:
            if len(start_col_dist) != n_samples:
                logging.warning(f"   [Sample] start_col_dist length ({len(start_col_dist)}) != n_samples ({n_samples}). Truncating or repeating.")
                # 簡單處理：如果長度不對，就截斷或重複
                start_col_dist = (start_col_dist * (n_samples // len(start_col_dist) + 1))[:n_samples]
            prompts = start_col_dist
            logging.info("   [Sample] Using provided Context Distribution (GTT Mode).")
        else:
            prompts = [start_col] * n_samples
            logging.info(f"   [Sample] Using single start_col: '{start_col}'")

        # 批次生成 (避免一次塞爆記憶體)
        batch_size = self.batch_size
        
        with torch.no_grad():
            for i in tqdm(range(0, n_samples, batch_size), desc="Generating"):
                batch_prompts = prompts[i : i + batch_size]
                
                # Tokenize prompts
                inputs = self.tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True).to(device)
                
                # Generate
                # 注意：pad_token_id 設為 eos_token_id 是 GPT2 的慣例
                output_sequences = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_length=max_length,
                    do_sample=True,
                    temperature=temperature,
                    top_k=k,
                    pad_token_id=self.tokenizer.eos_token_id 
                )
                
                # Decode
                generated_texts = self.tokenizer.batch_decode(output_sequences, skip_special_tokens=True)
                generated_data.extend(generated_texts)

        # 轉換回 DataFrame
        # 這裡需要將生成的文本 (Column is Value, ...) 轉回 Table
        # 為了兼容性，我們先用簡單的 split 處理，實際上 be_great 內部有 _convert_to_dataframe
        # 但這裡我們直接調用內部靜態方法或自己處理比較保險
        
        # 嘗試使用 GReaT 內建轉換 (如果有暴露出來)
        try:
            # 這是 GReaT 內部的邏輯，我們模仿它
            df_gen = _array_to_dataframe(generated_data, columns=self.columns)
            return df_gen
        except Exception as e:
            logging.warning(f"   [Sample] DataFrame conversion warning: {e}. Trying raw parsing.")
            # Fallback parsing logic
            rows = []
            for text in generated_data:
                # 假設格式: "Col1 is Val1, Col2 is Val2"
                row = {}
                parts = text.split(", ")
                for part in parts:
                    if " is " in part:
                        k, v = part.split(" is ", 1)
                        row[k.strip()] = v.strip()
                rows.append(row)
            return pd.DataFrame(rows)