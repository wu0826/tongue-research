# PROJECT_SPEC.md

舌診研究系統：影像預處理→舌體分割→ROI／Mask Adapter→舌象與體質分類→後續知識檢索與飲食建議。研究用途，不當作已驗證的臨床系統。

目前交付為四模型選定權重、訓練程式與必要依賴；任務／類別取自 configs/tongue_features.yaml，權重身份取自 checkpoints/manifest.json。推論僅輸出四項舌象 categorical 特徵。

資料、標註、固定名單、既有結果與 Excel 已依使用者要求移除。精簡內容不能完整重現歷史切分或續訓，重訓前需恢復輸入。保留模型與各訓練分支，以便未來重新比較；不要因舊檔移除而捏造歷史結果。

優先順序：AGENTS.md 工作規則→TASKS.md 執行順序→本檔範圍→SYSTEM_ARCHITECTURE.md 技術結構；模型與實驗規劃以 PROJECT_PLAN.md 為準。
