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

# ==========================================
# 1. 自適應圖建構器 (Adaptive Graph Constructor)
# ==========================================
class AdaptiveGraphConstructor:
    """
    負責將表格資料轉換為圖結構，並使用自適應半徑修剪 (Adaptive Radius Pruning)。
    """
    def __init__(self, min_k=2, max_k=20, alpha=1.0, metric='euclidean'):
        """
        :param min_k: 每個節點最少保留的鄰居數 (避免孤立點)
        :param max_k: 搜尋的候選鄰居上限
        :param alpha: 自適應係數。R_i = mean + alpha * std
        """
        self.min_k = min_k
        self.max_k = max_k
        self.alpha = alpha
        self.metric = metric
        self.encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        self.scaler = MinMaxScaler()
        # [新增] 用於儲存最後一次建圖的邊數，供外部報告使用
        self.last_edge_count = 0 

    def fit_transform(self, df):
        print(f"\n[Graph Construction] 啟動自適應 KNN (max_k={self.max_k}, alpha={self.alpha})...")
        
        # 1. 預處理 (數值化 + 正規化)
        # 注意：這裡的處理僅用於「計算距離建圖」，不影響後續 LLM 看到的原始文字
        df_encoded = df.copy()
        
        # 處理類別欄位
        object_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(object_cols) > 0:
            df_encoded[object_cols] = self.encoder.fit_transform(df[object_cols].astype(str))
        
        # 填補缺失值 (避免 KNN 報錯)
        df_encoded = df_encoded.fillna(df_encoded.mean(numeric_only=True)).fillna(0)
        
        # 正規化 (0-1)，對歐式距離至關重要
        X = self.scaler.fit_transform(df_encoded.values)
        
        # 2. 初始 KNN 搜尋
        n_samples = len(df)
        # 防呆：如果資料筆數比 max_k 還少，就調整 max_k
        effective_max_k = min(self.max_k, n_samples - 1)
        effective_min_k = min(self.min_k, effective_max_k)
        
        # 這裡設定 n_neighbors = effective_max_k + 1 是因為 KNN 會包含自己
        nbrs = NearestNeighbors(n_neighbors=effective_max_k + 1, metric=self.metric, n_jobs=-1)
        nbrs.fit(X)
        distances, indices = nbrs.kneighbors(X)
        
        # 3. 自適應修剪 (Adaptive Pruning)
        # logic: 對每個 row，算鄰居距離分佈，決定動態閾值
        
        # 排除自己 (index 0 通常是自己)
        neighbor_dists = distances[:, 1:]
        neighbor_indices = indices[:, 1:]
        
        mean_dists = np.mean(neighbor_dists, axis=1)
        std_dists = np.std(neighbor_dists, axis=1)
        
        # 計算動態閾值
        adaptive_thresholds = mean_dists + self.alpha * std_dists
        
        # 計算保底閾值 (第 min_k 個鄰居的距離)
        # 注意 index: effective_min_k - 1
        guaranteed_thresholds = neighbor_dists[:, effective_min_k - 1]
        
        # 最終閾值：兩者取大 (確保至少有 min_k 個鄰居)
        final_thresholds = np.maximum(adaptive_thresholds, guaranteed_thresholds)
        
        edge_sources = []
        edge_targets = []
        pruned_count = 0
        total_potential = n_samples * effective_max_k
        
        # 建立邊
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
        
        # 轉成 PyTorch Geometric Data 格式
        edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
        x = torch.tensor(X, dtype=torch.float)
        
        # [關鍵修改] 儲存邊的數量，讓 run_gtt_weighted.py 可以讀取並寫入報告
        self.last_edge_count = edge_index.shape[1]
        
        print(f" -> 總候選邊數: {total_potential}")
        print(f" -> 修剪掉邊數: {pruned_count} ({(pruned_count/total_potential)*100:.1f}%)")
        print(f" -> 最終保留邊數: {self.last_edge_count}")
        
        return Data(x=x, edge_index=edge_index), df

# ==========================================
# 2. GNN 結構學習器 (Structure Learner)
# ==========================================
class StructureLearner(torch.nn.Module):
    """
    GNN 模型：負責學習節點的 Embedding，並透過 Attention 機制提供解釋。
    """
    def __init__(self, num_features, hidden_dim=64):
        super().__init__()
        # Layer 1: 多頭注意力，用於捕捉豐富的鄰居關係
        self.conv1 = GATConv(num_features, hidden_dim, heads=4, concat=True)
        # Layer 2: 聚合資訊，這裡 heads=1 方便輸出
        self.conv2 = GATConv(hidden_dim * 4, num_features, heads=1, concat=False)

    def forward(self, x, edge_index, return_attention=False):
        # 第一層回傳 attention weights (alpha)
        # alpha shape: (num_edges, num_heads)
        x, (edge_index_alpha, alpha) = self.conv1(x, edge_index, return_attention_weights=True)
        x = F.elu(x)
        x = self.conv2(x, edge_index)
        
        if return_attention:
            return x, (edge_index_alpha, alpha)
        return x

# ==========================================
# 3. 解釋生成器 (Graph Narrator)
# ==========================================
class GraphNarrator:
    """
    負責將 GNN 的數學權重 (Attention) 轉譯為 LLM 的文字 Prompt。
    """
    def __init__(self, gnn_model, graph_data, raw_df):
        self.gnn = gnn_model
        self.data = graph_data
        self.df = raw_df
        self.gnn.eval()

    def generate_prompt(self, row_idx, top_k=3):
        # 1. 取得 Attention Weights
        with torch.no_grad():
            _, (edge_index, alpha) = self.gnn(self.data.x, self.data.edge_index, return_attention=True)
        
        # 2. 處理權重 (多頭取平均)
        weights = alpha.mean(dim=1)
        
        # 3. 找出該節點關注的鄰居
        # edge_index[0] 是 Source (起點), edge_index[1] 是 Target (終點)
        # 在 PyG 中，Target <- Source。我們想知道 "Row_i 聚合了誰"，所以找 Target == row_idx
        mask = (edge_index[1] == row_idx) 
        
        neighbors = edge_index[0][mask]
        neighbor_weights = weights[mask]
        
        if len(neighbors) == 0:
            return "Context: Isolated data point. | "

        # 4. 排序並取 Top-K
        k = min(top_k, len(neighbors))
        top_indices = neighbor_weights.argsort(descending=True)[:k]
        top_neighbors = neighbors[top_indices].tolist()
        
        # 5. 生成文字 (Verbalization)
        neighbor_texts = []
        for n_idx in top_neighbors:
            # 將鄰居的資料轉成字串 "Col=Val"
            # 注意：這裡的 self.df 應該是篩選過後的 features (在 run_gtt_weighted.py 中傳入的)
            vals = [f"{c}={v}" for c, v in self.df.iloc[n_idx].items()]
            neighbor_texts.append(f"({' '.join(vals)})")
        
        context_str = " ".join(neighbor_texts)
        
        # 6. 組裝 Prompt
        # run_gtt_weighted.py 會再處理移除 " | "，這裡保留格式以維持相容性
        prompt = f"Context: Neighborhood similar to {context_str} | "
        return prompt

# ==========================================
# 4. 測試區塊 (Pipeline Demo)
# ==========================================
if __name__ == "__main__":
    print("=== Running Graph Module Demo ===")
    
    # 1. 模擬資料
    raw_data = {
        'Age': [55, 60, 55, 80, 25, 26, 82],
        'Sex': ['M', 'F', 'M', 'F', 'M', 'M', 'F'],
        'CPK': [150, 200, 145, 5000, 50, 60, 4800],
        'Label': ['Normal', 'Normal', 'Normal', 'High_Risk', 'Low_Risk', 'Low_Risk', 'High_Risk']
    }
    df = pd.DataFrame(raw_data)
    print("Original Data:\n", df)

    # 2. 建圖
    constructor = AdaptiveGraphConstructor(min_k=1, max_k=4, alpha=0.5)
    graph, df_clean = constructor.fit_transform(df)

    # 3. GNN 學習 (初始化)
    gnn = StructureLearner(num_features=graph.num_features)
    
    # 4. 生成解釋
    narrator = GraphNarrator(gnn, graph, df)
    
    print("\n=== Explanation Generation Test ===")
    test_rows = [0, 3] # 測試 Normal 和 High_Risk
    for idx in test_rows:
        prompt = narrator.generate_prompt(idx, top_k=2)
        print(f"\nRow {idx} Prompt:\n{prompt}")
        print("-" * 50)
    
    # 測試是否正確儲存邊數
    print(f"\n[Test] Last Edge Count: {constructor.last_edge_count}")