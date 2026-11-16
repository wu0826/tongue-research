# TonguExpert RSI：預先固定協定

使用者已授權開始。目標是最終封存 test 上四個任務等權平均 ACC >= 90%，並完整遵守學術誠信；不保證達標。四項分別為苔色、舌色、裂紋嚴重度、齒痕嚴重度，unknown=-100，不是陰性。每項 ACC 是該任務已知標籤的正確率；平均不是四項同時正確率。另報 AUC、macro Precision／Recall／F1、support 與不確定性。主要指標由先前規劃的 Macro-F1 依使用者最新要求改為 ACC，此調整在新實驗結果產生前固定。

## 研究流程與邊界

1. goal：固定協定、資料、主要指標與候選預算。files：configs/tonguexpert_rsi_v1.yaml。expected effect：公平且可重現。how to test：協定時間、設定／實作／資料 hash 在首次新訓練前凍結。
2. goal：TonguExpert 單來源與 train 內三折群組分層。files：datasets/tonguexpert_rsi.py。expected effect：同 fold 配對比較；不借 val/test 擴量。how to test：原 1284/143、每折群組／像素互斥、train-only class counts、原始人工標註 hash 及影像內容。
3. goal：分析錯誤、形成可否證假設。files：scripts/analyze_tonguexpert_errors.py。expected effect：優先處理過擬合與錯誤信心。how to test：重算歷史開發預測；內層候選只依固定 folds 的結果評選。
4. goal：每次最小修改前查證現存論文及技術。files：本文件及候選 evidence 記錄。expected effect：方法／程式／測試逐項對照。how to test：有原始來源、適用條件、與原研究的差異、測試對應，才允許候選進入訓練。
5. goal：最小獨立變更。files：trainers/tonguexpert_rsi.py。expected effect：保留原 baseline，逐因素歸因。how to test：epsilon=0 的 CE 與 baseline 一致、unknown 無梯度、EMA 更新／resume、資料順序／初始權重配對。
6. goal：測試後正式控制實驗。files：scripts/run_tonguexpert_rsi.py。expected effect：真實100 epochs，無短程成績篩選。how to test：全量曝光、更新計數、finite loss／gradient、336、batch8、checkpoint。前三輪只作容量檢查，仍屬100輪排程。
7. goal：獨立驗證。files：scripts/verify_tonguexpert_rsi.py。expected effect：權重／CSV／指標相符。how to test：新程序FP32全val推論、所有target和機率重算；固定epoch100為主要評選點，best僅探索。
8. goal：保留／回退並改善提案策略。files：實驗 archive／decision ledger。expected effect：失敗可追溯、不重複盲試。how to test：固定ACC晉級門檻、F1不下降、逐任務Recall容許下降3pp；下一輪仍須經步驟4。
9. goal：多seed／四模型確認。files：confirmation結果。expected effect：避免只挑最高seed。how to test：42/43/44配對baseline／內層鎖定候選，所有結果完整揭露。每個模型分別判定是否採用候選。
10. goal：方法鎖定後單次封存test。files：final_selection.json／sealed_test_session.json。expected effect：真正的最終獨立評估。how to test：測試前鎖定模型與固定seed42／epoch100、權重hash；選定管線與同模型baseline在同一預先指定session推論，完整保留，測試後不改選模。

## 預先固定的決策

內層baseline為ConvNeXt-Tiny、seed42、3folds。第一輪六單因素：head_lr=3e-4、weight_decay=1e-3、dropout=.2、label_smoothing=.05、EMA=.999、小角度旋轉±5°。其他參數沿用基準。不得變更人工標籤；不以test選參數、epoch、seed、模型或推論變換。

第二輪至多兩個組合：先以第一輪配對平均ACC增益由高到低排序（其次F1，再candidate_id），只從ACC>baseline、F1不下降、Recall門檻通過的因素中產生。取前兩因素的組合；若至少三因素，另取前三因素的組合。不新增參數值、不超過八候選；每個組合獨立保留先前來源與適用性證據。兩輪均評估三folds，接受條件：平均ACC增益>=1pp、至少2/3 folds正增益、平均Macro-F1不下降、每個任務平均macro Recall下降不超過3pp。分數用未四捨五入值；未達者保留失敗記錄。

候選先依內層條件排序鎖定一個。沒有候選通過則四模型只執行baseline三seeds，如實報告未改善。每模型確認候選時，平均ACC須高於baseline、至少2/3 seeds正增益且F1／Recall門檻通過才採用。最終從四個已選管線以143張開發val的三seed平均ACC選模型（其次F1，再model_name），實際最終checkpoint固定seed42，不挑最佳seed，不做未宣告ensemble／TTA。未改善的模型保留baseline。最多3+8*3+4*3*2=51條100-epoch軌跡，不含另立協定的ROI研究。

baseline與候選每fold同初始化、資料順序與batch。OOM改batch4/2/1時，整個相同模型／階段的配對比較重新以一致batch執行，保留失敗attempt；不能比較不同batch的候選。若基礎程式錯誤或資料問題，停止數值實驗，記錄原因；修正後新版本協定，不覆蓋舊數值結果。

源影像原切分不變；訓練僅1284張，143張val已曾用於研究，不能稱為全新獨立資料。599張test封存，其中159張有至少一項已知人工特徵真值；只有最終session可讀測試影像進行模型推論。無patient_id，已知群組／hash控制不保證受試者獨立。對test做2000次群組bootstrap，另報95%區間；點估計>=90%不代表區間下界也>=90%或已具臨床效能。

## 方法與現存論文／技術的對照（新實驗前查證）

查證日期：2026-11-14。優先使用原始論文、作者資料及本機PyTorch2.4.0實作；每個候選附本段適用性紀錄再進入最小修改與訓練。不以摘要支持不存在的舌診實驗，不移植論文的改善百分比。

| ID | 原始來源 | 本案對應／限制／必要測試 |
|---|---|---|
| rsi | [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) | 借用修改、實證評估、archive與策略更新。原研究是coding agents；本案是有界實驗流程，不宣稱重現或保證持續改善。測試候選預算與不可修改評估器。 |
| adamw | [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | decoupled decay；原研究未證明本案lr／wd最佳值。只比較指定參數，測試optimizer groups與排程。 |
| dropout | [Dropout](https://jmlr.org/papers/v15/srivastava14a.html) | 減少共同適應；僅改task前dropout .1→.2，encoder內建dropout不另改。eval停用；測試p與初始參數相同。 |
| smoothing | [When Does Label Smoothing Help?](https://proceedings.neurips.cc/paper_files/paper/2019/hash/f1748d6b0fd9d439f71450117eba2725-Abstract.html) | 多類別過度自信／校準。只對已知標籤，在weighted CE中epsilon=.05；不宣稱能修正人工標籤。測試手算loss／梯度與epsilon0等價。 |
| ema | [EMA: Dynamics and Benefits](https://arxiv.org/abs/2411.18704) | 研究指出平均模型有不同泛化行為；轉用本案AdamW需實驗。從初始化複製，成功step後參數=.999*shadow+.001*online；計數、buffers、resume與末輪train-only BN統計另測。 |
| rotation | [torchvision 0.19 rotate](https://docs.pytorch.org/vision/0.19/generated/torchvision.transforms.functional.rotate.html) | 既有transform的±5°、bilinear／expand／letterbox，未改RGB色值規則；這是姿態不變性假設，不是已有舌診效益證明。測試train啟用／val停用、形狀、無hue或CLAHE。 |
| ce | [PyTorch2.4 CrossEntropyLoss](https://docs.pytorch.org/docs/2.4/generated/torch.nn.CrossEntropyLoss.html) | weight／smoothing／ignore_index；本機source與測試為實作準據，明確遮罩unknown、跳過全unknown任務。 |
| selection | [Cawley & Talbot 2010](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf) | 選模也會過擬合；固定內層folds與搜尋預算，143val僅確認，test一次封存評估。仍須揭露有限資料與探索性選模偏差。 |

## 另立協定的後續分支

ROI／Mask Adapter只有當錯誤證據支持背景干擾時才另立實驗、文獻／mask來源／分割品質查證、資料隔離、容量測試與預算。目前SegFormer為placeholder，現有MaskAdapter主要是全域面積訊號，不假定它已是空間注意力。本輪不以未實作方法替代baseline。
