"""Assemble, verify and notify about the completed constitution experiment."""

import argparse
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.constitution_ensemble import file_digest, read_json, write_json


def table(name, headers, rows, percent_columns=()):
    return {"name": name, "headers": headers, "rows": rows, "percent_columns": list(percent_columns)}


def assemble(output):
    import torch

    formal = output / "formal"
    dev = read_json(formal / "development.json")
    test = read_json(formal / "test.json")
    intake = read_json(output / "data" / "intake.json")
    lock = read_json(formal / "test_lock.json")
    protocol = read_json(formal / "protocol.json")
    config = protocol["config"]
    if dev["status"] != "development_complete" or test["status"] != "test_complete" or test["lock"] != lock:
        raise ValueError("Development, test and lock are inconsistent")
    if lock["development_sha256"] != file_digest(formal / "development.json"):
        raise ValueError("Development report changed")
    if test["prediction_sha256"] != file_digest(formal / "test_probabilities.json"):
        raise ValueError("Test prediction data changed")
    variants, members, seeds = lock["prespecified_variants"], config["members"], config["training"]["seeds"]
    classes = test["classes"]
    method_rows, fit_rows, feature_rows, phenotype_predictions = [], [], [], []
    for member in members:
        for seed in seeds:
            state = torch.load(formal / "runs" / member / str(seed) / "result.pt", map_location="cpu", weights_only=True)
            if state["signature"] != lock["signature"]:
                raise ValueError("Run does not match the frozen protocol")
            for variant in variants:
                run = state["variants"][variant]
                if run["epoch"] != dev["selected_epochs"][str(seed)][variant][member]:
                    raise ValueError("Selected epoch differs from the development report")
                metric = run["metrics"]
                method_rows.append([variant, member, seed, run["epoch"], metric["macro_f1"], metric["accuracy"],
                                    metric["recall"]])
                if len(run["history"]) != config["training"]["head_epochs"]:
                    raise ValueError("Constitution epoch trace is incomplete")
                fit_rows.extend([
                    [variant, member, seed, row["epoch"], row["train_loss"], row["dev_loss"], row["dev_macro_f1"],
                     row["dev_accuracy"], row["dev_macro_recall"]] for row in run["history"]
                ])
            for fold, phases in state["phenotype_traces"].items():
                for phase, trace in phases.items():
                    expected = config["training"]["head_epochs" if phase == "frozen" else "fine_tune_epochs"]
                    if [item["epoch"] for item in trace] != list(range(1, expected + 1)):
                        raise ValueError("Phenotype epoch trace is incomplete")
                    feature_rows.extend([
                        [phase, member, seed, fold, row["epoch"], row["train_loss"], row["images"],
                         row["known_labels"], row["updates"], row["lr"][0],
                         row["lr"][1] if len(row["lr"]) == 2 else None] for row in trace
                    ])
            for group, ids, key in (
                ("train OOF", state["train_ids"], "oof_phenotype_probabilities"),
                ("dev", state["dev_ids"], "dev_phenotype_probabilities"),
            ):
                phenotype_predictions.extend([
                    [group, phase, member, seed, image_id, *values]
                    for phase, matrix in state[key].items()
                    for image_id, values in zip(ids, matrix.tolist(), strict=True)
                ])
    for seed in seeds:
        for variant in variants:
            metric = dev["metrics"][str(seed)][variant]["ensemble"]
            method_rows.append([variant, "ensemble", seed, None, metric["macro_f1"], metric["accuracy"],
                                metric["recall"]])
    test_totals = [
        [variant, key, metric["num_targets"], metric["macro_f1"], metric["accuracy"], metric["recall"], metric["auc"]]
        for variant, items in test["metrics"].items() for key, metric in items.items()
    ]
    contrasts = [
        [name, value["macro_f1_delta"], *value["ci95"], value["paired_samples"], value["replicates"]]
        for name, value in test["contrasts"].items()
    ]
    by_class = [
        [variant, key, item["class_name"], item["support"], item["precision"], item["recall"], item["f1"]]
        for variant, items in test["metrics"].items() for key, metric in items.items() for item in metric["per_class"]
    ]
    confusion = [
        [variant, key, classes[index], *row]
        for variant, items in test["metrics"].items() for key, metric in items.items()
        for index, row in enumerate(metric["confusion_matrix"])
    ]
    constitution_predictions = []
    for subset in ("dev", "test"):
        prediction = read_json(formal / f"{subset}_probabilities.json")
        expected = intake["counts"][subset] * len(variants) * (len(members) + 1) * (len(seeds) if subset == "dev" else 1)
        if len(prediction) != expected:
            raise ValueError("Incomplete image-level constitution predictions")
        for row in prediction:
            values = row["probabilities"]
            prediction_index = max(range(len(values)), key=values.__getitem__)
            constitution_predictions.append([subset, row["variant"], row["model"], row["seed"], row["sample_id"],
                                             classes[row["target"]], classes[prediction_index], *values])
    cohort_rows = []
    for split, counts in intake["class_counts"].items():
        cohort_rows.extend([[split, cls, counts[cls]] for cls in classes])
    audit_rows = [[name, value] for name, value in intake["exclusion_counts"].items()]
    summary_rows = [
        ["資料", "Train / Dev / Test", " / ".join(str(intake["counts"][item]) for item in ("train", "dev", "test")),
         "測試於開發結果與模型選擇鎖定後解封"],
        ["資料", "規則及參考標註來源", "獨立性未確認", "體質階段保留測試"],
        ["比較", "開發集單模型對照", lock["reference"], "B 組，三個 seeds 平均 Macro-F1"],
        ["比較", "開發集選擇的 B 版", lock["selected_variant"], f"局部微調勝出 {dev['partial_wins']}/{len(seeds)} 個 seeds"],
        ["測試", "固定 Seed", lock["selected_seed"], "所有預先指定組別同一批測試影像"],
    ]
    for variant in variants:
        dev_score = dev["mean_macro_f1"][variant]["ensemble"]["mean"]
        test_score = test["metrics"][variant]["ensemble"]["macro_f1"]
        summary_rows.append(["集成 Macro-F1", variant, f"{dev_score:.2%} / {test_score:.2%}", "三 seed 開發平均 / 固定 seed 測試"])
    for name, delta, low, high, *_ in contrasts:
        summary_rows.append(["測試配對差值", name, f"{delta*100:+.2f} pp", f"95% CI {low*100:+.2f} 至 {high*100:+.2f} pp"])
    tabs = [
        table("結果摘要", ["分類", "項目", "結果", "說明"], summary_rows),
        table("開發最佳 Epoch", ["組別", "模型", "Seed", "Epoch", "Macro-F1", "Accuracy", "Macro Recall"],
              method_rows, (4, 5, 6)),
        table("封存測試", ["組別", "模型", "樣本數", "Macro-F1", "Accuracy", "Macro Recall", "AUC"],
              test_totals, (3, 4, 5, 6)),
        table("測試配對差值", ["比較", "Δ Macro-F1", "95% CI 下限", "95% CI 上限", "樣本數", "Bootstrap 次數"],
              contrasts, (1, 2, 3)),
        table("測試各類指標", ["組別", "模型", "體質", "樣本數", "Precision", "Recall", "F1"], by_class, (4, 5, 6)),
        table("測試混淆矩陣", ["組別", "模型", "人工體質", *classes], confusion),
        table("體質逐 Epoch", ["組別", "模型", "Seed", "Epoch", "Train Loss", "Dev Loss", "Dev Macro-F1",
                               "Dev Accuracy", "Dev Macro Recall"], fit_rows, (6, 7, 8)),
        table("舌象逐 Epoch", ["組別", "模型", "Seed", "折", "Epoch", "Train Loss", "影像數", "已知標註數",
                               "更新次數", "LR 1", "LR 2"], feature_rows),
        table("體質逐張機率", ["切分", "組別", "模型", "Seed", "影像 ID", "人工體質", "預測體質", *classes],
              constitution_predictions, tuple(range(7, 7 + len(classes)))),
        table("舌象逐張機率", ["切分", "組別", "模型", "Seed", "影像 ID", *config["phenotypes"]],
              phenotype_predictions, tuple(range(5, 5 + len(config["phenotypes"])))),
        table("切分與類別", ["切分", "體質", "影像數"], cohort_rows),
        table("排除清單摘要", ["原因", "影像或標註數"], audit_rows),
        table("來源與版本", ["項目", "值"], [
            ["原始工作簿 SHA256", intake["workbook_sha256"]], ["實驗設定 SHA256", protocol["config_sha256"]],
            ["封存測試 SHA256", lock["test_manifest_sha256"]], ["開發報告 SHA256", lock["development_sha256"]],
            ["逐張測試預測 SHA256", test["prediction_sha256"]], ["歷史原圖篩查數", intake["historical_images_screened"]],
            ["整條模型外部獨立性", str(test["external_chain_verified"])],
            ["詳細規則與資料稽核", "data/intake.json；data/rules.json；data/exclusions.json"],
            ["完整結果與模型", "formal/development.json；formal/test.json；formal/runs/"],
        ]),
    ]
    write_json(output / "report_tables.json", tabs)


def verify(output):
    from openpyxl import load_workbook

    target = output / "DL_result.xlsx"
    with ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt XLSX ZIP")
    tables = read_json(output / "report_tables.json")
    book = load_workbook(target, read_only=True, data_only=True)
    try:
        if book.sheetnames != [item["name"] for item in tables]:
            raise ValueError("Workbook sheets differ from the verified report tables")
        for sheet, item in zip(book.worksheets, tables, strict=True):
            actual = list(sheet.iter_rows(values_only=True))
            expected = [item["headers"], *item["rows"]]
            if len(actual) != len(expected):
                raise ValueError(f"Workbook row count mismatch in {sheet.title}")
            for row, reference in zip(actual, expected, strict=True):
                for value, source in zip(row, reference, strict=True):
                    if isinstance(source, float):
                        if value is None or abs(source - value) > 1e-12:
                            raise ValueError(f"Workbook numeric mismatch in {sheet.title}")
                    elif value != source:
                        raise ValueError(f"Workbook value mismatch in {sheet.title}")
    finally:
        book.close()
    write_json(output / "report_verified.json", {
        "status": "verified", "workbook_sha256": file_digest(target),
        "source_tables_sha256": file_digest(output / "report_tables.json"), "sheets": len(tables),
    })
    print(f"Verified workbook: {target}", flush=True)


def notify(output, pid):
    from scripts.notify_training_completion import show, wait_for_exit

    code = wait_for_exit(pid)
    try:
        target = output / "DL_result.xlsx"
        if code or file_digest(target) != read_json(output / "report_verified.json")["workbook_sha256"]:
            raise ValueError(f"程序代碼 {code}")
        report = read_json(output / "formal" / "test.json")
        values = report["contrasts"]
        message = "\n".join([
            f"四模型、三個 seeds 均完成，DL_result.xlsx 已核對。",
            f"封存測試：{report['samples']} 張，已完成體質階段保留測試。",
            f"集成相對單模型：{values['ensemble_gain_frozen_B']['macro_f1_delta'] * 100:+.2f} 個百分點",
            f"加入規則：{values['rules_gain_frozen']['macro_f1_delta'] * 100:+.2f} 個百分點",
            f"局部微調：{values['partial_gain_B']['macro_f1_delta'] * 100:+.2f} 個百分點",
        ])
        print(message, flush=True)
        show("體質集成實驗完成", message, target)
    except (OSError, ValueError, KeyError) as error:
        message = f"實驗包裝程序提早結束或結果尚待驗證。{error}\n請查看實驗資料夾中的記錄。"
        print(message, flush=True)
        show("體質集成實驗需檢查", message, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["assemble", "verify", "notify"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pid", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "notify":
        if not args.pid:
            parser.error("notify requires --pid")
        notify(output, args.pid)
    elif args.action == "assemble":
        assemble(output)
    else:
        verify(output)


if __name__ == "__main__":
    main()
