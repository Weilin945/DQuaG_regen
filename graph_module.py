# filename: graph_module.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OrdinalEncoder, MinMaxScaler
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
from transformers import AutoTokenizer

# ==========================================
# 1. 自適應圖建構器 (Adaptive Graph Constructor)
# ==========================================
class AdaptiveGraphConstructor:
    def __init__(self, min_k=2, max_k=20, alpha=1.0, metric='euclidean'):
        self.min_k = min_k
        self.max_k = max_k
        self.alpha = alpha
        self.metric = metric
        self.encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        self.scaler = MinMaxScaler()
        self.last_edge_count = 0 

    def fit_transform(self, df):
        print(f"\n[Graph Construction] 啟動自適應 KNN (max_k={self.max_k}, alpha={self.alpha})...")
        df_encoded = df.copy()
        object_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(object_cols) > 0:
            df_encoded[object_cols] = self.encoder.fit_transform(df[object_cols].astype(str))
        
        df_encoded = df_encoded.fillna(df_encoded.mean(numeric_only=True)).fillna(0)
        X = self.scaler.fit_transform(df_encoded.values)
        
        n_samples = len(df)
        effective_max_k = min(self.max_k, n_samples - 1)
        effective_min_k = min(self.min_k, effective_max_k)
        
        nbrs = NearestNeighbors(n_neighbors=effective_max_k + 1, metric=self.metric, n_jobs=-1)
        nbrs.fit(X)
        distances, indices = nbrs.kneighbors(X)
        
        neighbor_dists = distances[:, 1:]
        neighbor_indices = indices[:, 1:]
        
        mean_dists = np.mean(neighbor_dists, axis=1)
        std_dists = np.std(neighbor_dists, axis=1)
        
        adaptive_thresholds = mean_dists + self.alpha * std_dists
        guaranteed_thresholds = neighbor_dists[:, effective_min_k - 1]
        final_thresholds = np.maximum(adaptive_thresholds, guaranteed_thresholds)
        
        edge_sources = []
        edge_targets = []
        pruned_count = 0
        total_potential = n_samples * effective_max_k
        
        for i in range(n_samples):
            thresh = final_thresholds[i]
            for j in range(effective_max_k):
                dist = neighbor_dists[i, j]
                idx = neighbor_indices[i, j]
                if dist <= thresh:
                    edge_sources.append(i)
                    edge_targets.append(idx)
                else:
                    pruned_count += 1
        
        edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
        x = torch.tensor(X, dtype=torch.float)
        self.last_edge_count = edge_index.shape[1]
        
        print(f" -> 總候選邊數: {total_potential}")
        print(f" -> 修剪掉邊數: {pruned_count} ({(pruned_count/total_potential)*100:.1f}%)")
        print(f" -> 最終保留邊數: {self.last_edge_count}")
        return Data(x=x, edge_index=edge_index), df

# ==========================================
# 2. GNN 結構學習器 (Structure Learner)
# ==========================================
class StructureLearner(torch.nn.Module):
    def __init__(self, num_features, hidden_dim=64):
        super().__init__()
        self.conv1 = GATConv(num_features, hidden_dim, heads=4, concat=True)
        self.conv2 = GATConv(hidden_dim * 4, num_features, heads=1, concat=False)

    def forward(self, x, edge_index, return_attention=False):
        x, (edge_index_alpha, alpha) = self.conv1(x, edge_index, return_attention_weights=True)
        x = F.elu(x)
        x = self.conv2(x, edge_index)
        if return_attention:
            return x, (edge_index_alpha, alpha)
        return x

# ==========================================
# 3. 解釋生成器 (Graph Narrator) - [Hard Cap 版]
# ==========================================
class GraphNarrator:
    def __init__(self, gnn_model, graph_data, raw_df, model_name='distilgpt2'):
        self.gnn = gnn_model
        self.data = graph_data
        self.df = raw_df
        self.gnn.eval()
        
        try:
            print(f"   [GraphNarrator] Loading tokenizer: {model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as e:
            print(f"   [Warning] Tokenizer load failed: {e}. Using estimated count.")
            self.tokenizer = None

    def _get_token_count(self, text):
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            return int(len(text) / 3.5)

    def generate_prompt(self, row_idx, top_k=1):
        with torch.no_grad():
            _, (edge_index, alpha) = self.gnn(self.data.x, self.data.edge_index, return_attention=True)
        
        weights = alpha.mean(dim=1)
        mask = (edge_index[1] == row_idx) 
        neighbors = edge_index[0][mask]
        neighbor_weights = weights[mask]
        
        if len(neighbors) == 0:
            return "Context: Isolated. | "

        k = min(top_k, len(neighbors))
        top_indices = neighbor_weights.argsort(descending=True)[:k]
        top_neighbors = neighbors[top_indices].tolist()
        
        # ==================================================
        # [Nuclear Fix] 硬性上限 (Hard Token Cap)
        # ==================================================
        # 強制 Context 最多只能佔用 350 Tokens。
        # DistilGPT2 上限 1024 - 350 = 674 Tokens (留給 Target 的空間)。
        # 674 Tokens 對於 Parkinsons (19欄位) 是絕對足夠的。
        MAX_CONTEXT_TOKENS = 350
        
        neighbor_texts = []
        current_tokens = 0
        
        prefix = "Context: Sim: "
        current_tokens += self._get_token_count(prefix)
        
        for n_idx in top_neighbors:
            row_data = self.df.iloc[n_idx]
            feats = []
            for col, val in row_data.items():
                if isinstance(val, float):
                    val_str = f"{val:.2f}"
                else:
                    val_str = f"{val}"
                
                feature_str = f"{col}={val_str}"
                feature_cost = self._get_token_count(feature_str + " ")
                
                # 檢查是否超過硬性上限
                if current_tokens + feature_cost < MAX_CONTEXT_TOKENS:
                    feats.append(feature_str)
                    current_tokens += feature_cost
                else:
                    # 空間滿了，停止加入特徵
                    # feats.append("...")
                    break
            
            if feats:
                neighbor_texts.append(f"({' '.join(feats)})")
            
            # 只要滿了就停，不管 k 是多少
            if current_tokens >= MAX_CONTEXT_TOKENS:
                break
        
        context_str = " ".join(neighbor_texts)
        prompt = f"{prefix}{context_str} | "
        
        return prompt