# tongue-research

舌診 AI 訓練程式與四模型開發階段選定權重。2026-11-17 依使用者要求精簡；資料集、標註、固定名單、歷史輸出、Excel、製表圖片與製表腳本已移除。這不是完整實驗封存。

## 保留權重

`checkpoints/manifest.json` 記錄原始 checkpoint 路徑、SHA256 及選擇依據。四模型均固定 seed42、epoch100，沿用開發階段選定版本，沒有依 test 重選。主模型為 ConvNeXt-Tiny baseline；ViT-B/16、ResNet50、EfficientNetV2-S 為 H_combo3。權重未重新訓練或改寫，包含模型狀態及原 checkpoint metadata，未保留大型續訓 optimizer checkpoint。

```powershell
git lfs install
git clone https://github.com/wu0826/tongue-research.git
cd tongue-research
git lfs pull
conda env create -f environment.yml
conda activate tongue-research
python -B scripts/predict_selected.py --verify-only
python -B scripts/predict_selected.py --model convnext_tiny --image C:/path/to/image.jpg
```

推論入口不需要原始資料集或 ImageNet 權重。輸出為苔色、舌色、裂紋與齒痕四項 categorical 特徵；裂紋／齒痕只有 light／severe，不能推論未標註的 absence，也不輸出體質或臨床診斷。

## Codex Cloud

將私有 GitHub repository `wu0826/tongue-research` 加入 Codex Cloud 環境。從 repository 根目錄執行下列安裝指令。環境需有 Git LFS，以及支援 `venv` 的 Python 3.11 或 `uv`。

```bash
bash scripts/setup_codex_cloud.sh
```

腳本將 CPU 版 PyTorch 與共用依賴安裝至 `.venv-codex`，透過 Git LFS 取回四份權重，驗證 SHA256、strict state 載入和合成輸入 forward。後續使用 `.venv-codex/bin/python` 執行 Python 指令。本機 CUDA 環境使用 `environment.yml`。重訓、資料依賴測試和選用的分割／報表流程需要依各入口補齊資料與依賴。

## 訓練

`scripts/` 保留訓練、資料準備、評估及其相依入口；`models/`、`datasets/`、`trainers/`、`evaluators/` 與 `configs/` 保留原實作。`tests/` 為訓練協定與資料處理測試。數值程式未因清理而修改。原 YOLO 類別字典移至 `configs/shezhen_native_classes.yaml`，只調整 annotation policy 的讀取路徑，20 類定義不變。

重訓前須自行取得原資料與人工標註，依設定恢復 `data/` 固定名單、必要來源 registry、原始資料目錄及 `weights/` 的 ImageNet 權重。歷史名單與來源 hash 已移除，因此單靠本 repository 不能精確重現舊切分，也不能接續原訓練。勿以新切分冒充原封存 test。

常用入口：

```powershell
python -B scripts/run_tonguexpert_rsi.py --help
python -B scripts/run_independent_dataset_trial.py --help
python -B scripts/run_independent_dataset_training.py --help
python -B scripts/run_dataset_comparison.py --help
python -B scripts/train_segmentation.py --help
python -B scripts/train_classification.py --help
python -B -m unittest discover -s tests
```

以上訓練流程需先恢復對應輸入；部分歷史實際資料整合測試也依賴已移除的資料。`RSI_EXPERIMENT.md` 因 runner 的協定 hash 相依而保留原文，其中歷史輸出路徑並不代表檔案仍存在。完整深度微調、frozen-encoder／linear-probe 與 smoke 測試須保持區分。

精簡版驗證：157 項單元測試通過；四份權重均通過 SHA256、strict state 載入及合成輸入 forward。這些是程式／權重完整性驗證，沒有新增實際資料評估或改善宣稱。
