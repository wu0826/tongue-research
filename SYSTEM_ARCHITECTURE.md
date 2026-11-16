# SYSTEM_ARCHITECTURE.md

- configs/：路徑、超參數、任務／類別與獨立實驗 profile。
- datasets/：資料讀取、標註、固定切分檢查、Letterbox、同步影像／mask 增強。
- models/：分割／分類 backbone、categorical heads、ROI、mask-guided／Mask Adapter。
- trainers/：訓練、loss、optimizer／scheduler、precision、EMA 與 checkpoint。
- evaluators/：指標、配對晉級規則、probability metrics、linear-probe。
- scripts/：資料準備、訓練、推論、評估、驗證與訓練流程呼叫的報告入口；不含 Excel 製表流程。
- tests/：資料處理／訓練協定回歸測試；部分整合測試需另恢復資料。
- checkpoints/：四份未改寫的選定權重及來源 SHA256 manifest；Git LFS 保存二進位檔案。

新推論入口 scripts/predict_selected.py 直接建立未初始化預訓練的相同架構，strict 載入完整模型 state；ViT 適配336位置嵌入，使用 checkpoint 內原 preprocessing，無需 ImageNet 原權重或訓練資料。

原數值實作保留。歷史訓練／驗證入口需要自行恢復 data/、原始來源、registry 與 weights/；已移除舊輸出不當作現有依賴。
