# TASKS.md

最新任務（2026-11-17）：精簡為四模型開發階段選定權重與訓練程式／必要依賴，推送至 wu0826/tongue-research，確認遠端可取回後移除其他檔案與舊 Git 歷史。

驗收：
1. 四份 checkpoint SHA256 與原鎖定選擇相同；沒有依 test 重選。
2. Git LFS 儲存權重，main 指向精簡內容的新歷史；不攜帶舊大型 objects。
3. 推論入口不依賴已刪除的資料或 ImageNet 權重；四模型 strict 載入與合成 forward 通過。
4. 訓練程式與相依模組／config／環境檔保留；說明重新訓練所缺輸入。
5. 其他原始資料、非選定 checkpoint、歷程／報告、XLSX、製表圖片與製表腳本依使用者指示移除；刪除不表示原結果無效。

後續研究執行順序：恢復資料與固定切分→baseline／loader 驗證→分割→original／ROI／mask-guided 分類對照→獨立評估與結果登錄。無新訓練授權不自動啟動。
