# AGENTS.md

- 一律使用繁體中文；code、commands、paths、model／metric names 保持原文。
- 修改前先讀 PROJECT_SPEC.md、TASKS.md、SYSTEM_ARCHITECTURE.md、PROJECT_PLAN.md；先摘要計畫、核對現況、列出相關檔案與修改順序。
- 最小、模組化、可測試的修改；路徑／超參數使用 config，不擅自移除 baseline 或重構。
- 修改後說明檔案、原因與驗證；研究實驗規劃列 goal、files to change、expected effect、how to test。
- 不捏造結果或資料定義；unknown 不作陰性或 0；不使用 test 選模型、seed、epoch 或超參數；區分微調、linear-probe 與 smoke。
- 啟動背景訓練時即安排完成通知，追蹤訓練及報表程序至終止。所有組別與 seeds 跑完全部 epochs 且結果驗證後，主動提供各組開發集選定的最佳 epoch、指標、原圖配對差值、封存 test 狀態及報表連結。失敗或中斷時主動回報。優先用同一對話通知，對話無法接收背景推播時使用本機完成通知。
- 2026-11-17 使用者明確指定僅保留選定權重與訓練程式及必要依賴，其他資料、歷程、工作簿、製表圖片／腳本與舊 Git 歷史移除。此清理指示取代先前要求保留那些檔案的規則。
- 未來新 DL 研究結果仍統一彙整 DL_result.xlsx，保留完整原始證據，不只最佳分數；傳統 ML 不匯入、不改 ML_result.xlsx。現有工作簿已依清理指示移除，勿聲稱仍存在或已登錄。若再次實驗，依新工作範圍建立結果紀錄；工作簿鎖定須如實回報。
- 重訓須另取得資料、標註、固定名單、ImageNet 權重與必要來源 registry。不可聲稱本精簡 repository 能完整重現歷史實驗。
