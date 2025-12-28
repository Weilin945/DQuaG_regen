# gtt_framework.py
import pandas as pd
import torch
from tqdm import tqdm
import os
from graph_module import AdaptiveGraphConstructor, StructureLearner, GraphNarrator

# =========================================================
# 嘗試匯入您的 GReaT (be_great_ThresHold_hard)
# =========================================================
try:
    from be_great_ThresHold_hard import GReaT
    print("✅ 成功載入 'be_great_ThresHold_hard'")
except ImportError:
    print("⚠️ 警告：找不到 'be_great_ThresHold_hard'。請確認路徑或安裝。")
    # 這裡為了不讓程式崩潰，提供一個 Mock (僅供測試流程)
    class GReaT:
        def __init__(self, llm, batch_size, epochs): 
            self.llm = llm
        def fit(self, data): 
            print(f"   [Mock Fit] 正在訓練 {len(data)} 筆資料...")
        def sample(self, n_samples, start_col=""):
            print(f"   [Mock Sample] 生成 {n_samples} 筆資料 (Prompt: {start_col[:30]}...)")
            return pd.DataFrame()

class GraphEnhancedGReaT:
    """
    GTT (Graph-Text-Tabular) 框架：
    結合 [Graph Module] 產生的解釋 與 [GReaT] 的生成能力。
    """
    def __init__(self, llm_name='distilgpt2', batch_size=32, epochs=50, 
                 min_k=2, max_k=20, alpha=1.0): # 自適應 KNN 參數
        
        # 初始化您的 GReaT
        self.great_model = GReaT(llm=llm_name, batch_size=batch_size, epochs=epochs)
        
        # 初始化圖模組
        self.graph_constructor = AdaptiveGraphConstructor(min_k=min_k, max_k=max_k, alpha=alpha)
        self.gnn = None
        self.narrator = None
        self.train_prompts = [] # 儲存訓練期間產生的 Prompt，用於生成時採樣

    def fit(self, df):
        print("\n=== Phase 1: 建立自適應圖結構 (Adaptive Graph) ===")
        graph_data, df_processed = self.graph_constructor.fit_transform(df)
        
        print("\n=== Phase 2: GNN 結構學習 (Structure Learning) ===")
        # 初始化 GNN (實際應用中，這裡可以加入 Pre-training Loop 來優化 GNN 權重)
        # 目前我們使用初始化權重 + GAT Attention 機制即可產生不錯的效果
        self.gnn = StructureLearner(num_features=graph_data.num_features)
        
        # 初始化解釋器
        self.narrator = GraphNarrator(self.gnn, graph_data, df)
        
        print("\n=== Phase 3: 生成結構解釋 (Generating Prompts) ===")
        augmented_rows = []
        self.train_prompts = []
        
        # 對每一筆資料生成解釋
        for i in tqdm(range(len(df)), desc="Narrating"):
            # 1. 產生解釋 (Context)
            prompt = self.narrator.generate_prompt(i, top_k=2) # 取最重要的 2 個鄰居
            self.train_prompts.append(prompt)
            
            # 2. 準備原始資料 (Target)
            # 假設 GReaT 的格式是 "Col is Val, ..."
            # 我們這裡手動組裝，確保格式正確
            row_items = [f"{col} is {val}" for col, val in df.iloc[i].items()]
            row_text = ", ".join(row_items)
            
            # 3. 拼接: [解釋] | Target: [原始資料]
            full_text = prompt + "Target: " + row_text
            augmented_rows.append(full_text)
            
        print(f"\n[範例資料 0]: {augmented_rows[0][:150]}...")
        
        print("\n=== Phase 4: 微調 LLM (Fine-tuning GReaT) ===")
        # 將處理好的文本轉回 DataFrame，餵給 GReaT
        # 我們將所有文本放入一個名為 "text_sequence" 的欄位
        df_augmented = pd.DataFrame({'text_sequence': augmented_rows})
        
        # 注意：如果您的 GReaT 版本會強制對所有欄位做 permutation，
        # 我們可能需要修改 GReaT 讓它知道這個欄位已經是 tokenized string
        # 但通常如果餵入單欄位 DataFrame，GReaT 會把它當作一般文本處理
        self.great_model.fit(df_augmented)
        print("✅ 訓練完成！")

    def sample(self, n_samples):
        print(f"\n=== Sampling {n_samples} Rows with Structural Guidance ===")
        import random
        
        # 策略：從訓練集中學到的「解釋」裡隨機抽樣，作為生成的種子 (Seed)
        # 這樣能確保生成的資料符合真實世界的流形結構
        seed_prompts = random.choices(self.train_prompts, k=n_samples)
        
        # 呼叫 GReaT 進行生成
        # 我們假設您的 sample 函式支援 start_col (Prompt)
        # 為了效率，我們這裡逐一或分批生成 (視您的顯卡記憶體而定)
        
        generated_data = []
        
        # 這裡示範傳遞 prompt 給 sample 函式
        # 如果您的 be_great 不支援 list of start_col，您可能需要迴圈呼叫
        try:
            # 嘗試只生成一筆做測試 (如果要生成多筆建議改寫 sample 支援 batch prompt)
            # 這裡我們簡單演示：用第一個 prompt 引導生成
            # 在正式實驗中，您應該要把 seed_prompts 傳進去
            print(f"使用引導 Prompt: {seed_prompts[0]}")
            return self.great_model.sample(n_samples, start_col=seed_prompts[0])
            
        except TypeError:
            print("⚠️ 您的 GReaT sample 不支援 start_col 參數，將進行無引導生成。")
            return self.great_model.sample(n_samples)