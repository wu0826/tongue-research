# PROJECT_PLAN.md

2026-11-17 最新範圍：保存訓練程式、必要設定／環境／測試與四模型開發階段選定 checkpoint，建立 private GitHub repository tongue-research；移除其他本機資料及舊 Git 歷史。

現存權重：固定 seed42、epoch100；ConvNeXt-Tiny baseline 是原開發集三seed平均 ACC 選定的主模型；ViT-B/16、ResNet50、EfficientNetV2-S 保留各自開發階段選定的 H_combo3。清理不重新選模、不改寫權重、不新增評估成績。

歷史實驗包含兩來源配對／獨立100 epochs、20 epochs pilot、frozen-encoder linear-probe、TonguExpert RSI 與四模型 test。歷史結果與資料已依清理指示移除，不能聲稱完整封存仍可取用。

長期原計畫：語意分割 TransUNet／DeepLabV3／SegFormer；實例分割 YOLOv11-Seg／Mask R-CNN／SOLOv2；分類研究包含 ViT、TongueNet、ConvNeXt V2、EfficientNetV2；比較 original／segmented／ROI／mask-guided／Mask Adapter，體質／舌象 MTL、ASL，後續檢索與飲食建議。規劃模型不代表全部已實作；現存四個實際 checkpoint 型號以 manifest 為準。

後續順序：先恢復合法取得的資料及標註，固定切分／語義／hash，再驗證 loader／baseline，之後控制實驗、獨立核對與完整登錄結果；未另授權不自動訓練。未知標籤不計分；不同來源原生任務不能直接以 F1 排名資料品質；test 不調參。
