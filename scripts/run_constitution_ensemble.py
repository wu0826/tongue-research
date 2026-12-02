"""Run the frozen and partial constitution experiment with a sealed test manifest."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.constitution_ensemble import file_digest, prepare_cohort, read_json, source_path, write_json
from evaluators.constitution_ensemble import VARIANTS, paired_delta, summarize_members
from scripts.predict_selected import load_selected
from trainers import constitution_ensemble as training
from trainers.transfer_trainer import signature


def say(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def select_smoke(rows, per_class):
    counts = Counter()
    subset = []
    for row in rows:
        counts[row["target"]] += 1
        if counts[row["target"]] <= per_class:
            subset.append(row)
    return subset


def require_epochs(trace, epochs):
    if [item["epoch"] for item in trace] != list(range(1, epochs + 1)):
        raise ValueError("A registered training run has missing or duplicate epoch records")


def validate_rows(rows, config, *, has_folds):
    if not rows or len(rows) != len({row["sample_id"] for row in rows}):
        raise ValueError("Missing or duplicated image IDs")
    if set(row["target"] for row in rows) != set(range(len(config["classes"]))):
        raise ValueError("The cohort subset is missing a constitution class")
    for row in rows:
        if row["annotation_kind"] != "manual" or len(row["phenotypes"]) != len(config["phenotypes"]):
            raise ValueError(f"Invalid label contract for {row['sample_id']}")
        if has_folds and row["oof_fold"] not in range(config["split"]["folds"]):
            raise ValueError(f"No training fold for {row['sample_id']}")


def load_bundle(path, stamp):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["signature"] != stamp:
        raise ValueError(f"Stale experiment state: {path}")
    return state


def verify_inputs(output, names):
    intake = read_json(output / "data" / "intake.json")
    for name in names:
        if file_digest(output / "data" / name) != intake["hashes"][name]:
            raise ValueError(f"Frozen intake data changed: {name}")
    return intake


def representations(member, rows, config, device):
    say(f"{member} | verifying selected checkpoint and caching {len(rows)} images")
    if (config["training"]["normalization"] != "cuda_from_uint8"
            or config["training"]["heads_device"] != "cuda" or device.type != "cuda"):
        raise ValueError("This experiment uses the verified original-view and head math on CUDA")
    model, pipeline, _ = load_selected(member, str(device))
    model.requires_grad_(False)
    tail = training.EncoderTail(member, model.backbone)
    features, activations = training.extract_representations(
        model, tail, pipeline, rows, source_path(ROOT, config["image_root"]), config["training"]["image_batch_size"],
    )
    return model, features, activations


def fold_result(path, stamp, member, backbone, features, activations, labels, fit_indices, held,
                seed, parameters, name):
    fit_ids, held_ids = fit_indices.tolist(), held.tolist()
    if set(fit_ids) & set(held_ids):
        raise ValueError("Fold training and prediction IDs overlap")
    if path.is_file():
        result = load_bundle(path, stamp)
        if result["fit_indices"] != fit_ids or result["held_indices"] != held_ids:
            raise ValueError(f"Cached fold assignments changed: {path}")
    else:
        say(f"{member} seed{seed} {name} | {len(fit_ids)} fit, {len(held_ids)} predict")
        head, frozen_trace = training.fit_phenotypes(features[fit_indices], labels[fit_indices], seed, parameters)
        tail = training.EncoderTail(member, backbone, copy=True)

        def progress(epoch, epochs, loss):
            if epoch == 1 or epoch == epochs or epoch % 10 == 0:
                say(f"{member} seed{seed} {name} | partial {epoch}/{epochs} loss {loss:.4f}")

        tuned, partial_trace = training.fit_phenotypes(
            activations[fit_indices], labels[fit_indices], seed, parameters,
            tail=tail, initial=training.cpu_parameters(head), progress=progress,
        )
        batch = parameters["image_batch_size"]
        result = {
            "signature": stamp, "fit_indices": fit_ids, "held_indices": held_ids,
            "frozen": {
                "trace": frozen_trace, "head": training.cpu_parameters(head),
                "probability": training.phenotype_probabilities(head, features[held], batch),
            },
            "partial": {
                "trace": partial_trace, "head": training.cpu_parameters(tuned), "tail": training.tail_parameters(tail),
                "probability": training.phenotype_probabilities(tuned, activations[held], batch, tail),
            },
        }
        training.save_state(path, result)
    require_epochs(result["frozen"]["trace"], parameters["head_epochs"])
    require_epochs(result["partial"]["trace"], parameters["fine_tune_epochs"])
    return result


def train_seed(directory, stamp, member, model, features, activations, cohort, rules, seed, config):
    final_path = directory / "result.pt"
    if final_path.is_file():
        return load_bundle(final_path, stamp)
    parameters = {**config["training"], "phenotype_count": len(config["phenotypes"])}
    classes = config["classes"]
    rows = cohort["train"] + cohort["dev"]
    labels = training.phenotype_labels(rows)
    train_count = len(cohort["train"])
    train_indices = torch.arange(train_count)
    dev_indices = torch.arange(train_count, len(rows))
    assignments = torch.tensor([row["oof_fold"] for row in cohort["train"]])
    oof = {group: torch.full((train_count, len(config["phenotypes"])), float("nan")) for group in ("frozen", "partial")}
    folds = {}
    for fold in range(config["split"]["folds"]):
        fit_indices, held = train_indices[assignments != fold], train_indices[assignments == fold]
        if not len(held) or not len(fit_indices):
            raise ValueError("Incomplete cross-fitting partition")
        name = f"fold_{fold}"
        state = fold_result(directory / f"{name}.pt", stamp, member, model.backbone, features, activations,
                            labels, fit_indices, held, seed, parameters, name)
        for group in oof:
            oof[group][held] = state[group]["probability"]
        folds[name] = {group: state[group]["trace"] for group in oof}
    if any(not torch.isfinite(values).all() for values in oof.values()):
        raise ValueError("Fold predictions did not cover every training row")
    full = fold_result(directory / "full.pt", stamp, member, model.backbone, features, activations,
                       labels, train_indices, dev_indices, seed, parameters, "full")
    targets = torch.tensor([row["target"] for row in rows])
    variants = {}
    for variant, (group, use_rules) in VARIANTS.items():
        train_inputs = training.constitution_inputs(oof[group].to(features.device), rules, classes, use_rules)
        dev_inputs = training.constitution_inputs(full[group]["probability"].to(features.device), rules, classes, use_rules)
        result = training.fit_constitution(train_inputs, targets[train_indices], dev_inputs, targets[dev_indices],
                                           classes, seed, parameters)
        require_epochs(result["history"], parameters["head_epochs"])
        say(f"{member} seed{seed} {variant} | dev macro-F1={result['metrics']['macro_f1']:.4f} epoch={result['epoch']}")
        variants[variant] = result
    result = {
        "signature": stamp, "train_ids": [row["sample_id"] for row in cohort["train"]],
        "dev_ids": [row["sample_id"] for row in cohort["dev"]], "variants": variants,
        "phenotype_traces": {**folds, "full": {group: full[group]["trace"] for group in oof}},
        "oof_phenotype_probabilities": oof,
        "dev_phenotype_probabilities": {group: full[group]["probability"] for group in oof},
    }
    training.save_state(final_path, result)
    return result


def select_development(results, cohort, config, stamp, intake):
    parameters = config["training"]
    seeds, members = parameters["seeds"], config["members"]
    dev_ids = [row["sample_id"] for row in cohort["dev"]]
    runs, dev_predictions, dev_scores = {}, [], {}
    for seed in seeds:
        runs[str(seed)] = {}
        for variant in VARIANTS:
            predictions = {}
            for member in members:
                state = results[member, seed]
                if state["dev_ids"] != dev_ids:
                    raise ValueError("Cached development predictions do not match frozen image order")
                for fold in state["phenotype_traces"].values():
                    require_epochs(fold["frozen"], parameters["head_epochs"])
                    require_epochs(fold["partial"], parameters["fine_tune_epochs"])
                run = state["variants"][variant]
                require_epochs(run["history"], parameters["head_epochs"])
                predictions[member] = run["probabilities"].numpy()
            summary = summarize_members(predictions, cohort["dev"], config["classes"], members)
            for key, info in summary.items():
                dev_predictions.extend([
                    {"seed": seed, "variant": variant, "model": key, "sample_id": row["sample_id"],
                     "target": row["target"], "probabilities": probability}
                    for row, probability in zip(cohort["dev"], info["probabilities"], strict=True)
                ])
            runs[str(seed)][variant] = {key: info["metrics"] for key, info in summary.items()}
    for variant in VARIANTS:
        dev_scores[variant] = {}
        for member in (*members, "ensemble"):
            scores = [runs[str(seed)][variant][member]["macro_f1"] for seed in seeds]
            dev_scores[variant][member] = {"mean": float(np.mean(scores)), "by_seed": dict(zip(map(str, seeds), scores))}
    reference = max(members, key=lambda member: dev_scores["frozen_B"][member]["mean"])
    frozen_scores = dev_scores["frozen_B"]["ensemble"]["by_seed"]
    partial_scores = dev_scores["partial_B"]["ensemble"]["by_seed"]
    paired_seed_delta = {str(seed): partial_scores[str(seed)] - frozen_scores[str(seed)] for seed in seeds}
    partial_wins = sum(value > 0 for value in paired_seed_delta.values())
    chosen = "partial_B" if partial_wins >= 2 and np.mean(list(paired_seed_delta.values())) > 0 else "frozen_B"
    selected_epochs = {
        str(seed): {variant: {member: results[member, seed]["variants"][variant]["epoch"] for member in members}
                    for variant in VARIANTS} for seed in seeds
    }
    return {
        "status": "development_complete", "signature": stamp,
        "cohort_counts": intake["counts"], "classes": config["classes"], "seeds": seeds,
        "test_seed": parameters["test_seed"], "selected_epochs": selected_epochs, "metrics": runs,
        "mean_macro_f1": dev_scores, "frozen_B_reference": reference, "partial_minus_frozen_by_seed": paired_seed_delta,
        "partial_wins": partial_wins, "selected_B_variant": chosen,
        "test_variants_prespecified": list(VARIANTS), "test_status": "sealed_at_development_lock",
        "test_manifest_sha256": intake["hashes"]["sealed_test.json"],
        "test_scope": intake["test_label"], "rules_provenance": intake["rule_origin_independence"],
        "reference_label_independence": intake["reference_label_independence"],
    }, dev_predictions


def development(output, config, config_path, smoke, device):
    intake = verify_inputs(output, ("development.json", "rules.json"))
    data = output / "data"
    cohort = read_json(data / "development.json")
    rules = read_json(data / "rules.json")
    parameters = config["training"]
    experiment_output = output / (f"smoke-{file_digest(config_path)[:10]}" if smoke else "formal")
    if smoke:
        cohort = {key: select_smoke(rows, 5 if key == "train" else 2) for key, rows in cohort.items()}
        parameters.update(head_epochs=2, fine_tune_epochs=2, seeds=[parameters["test_seed"]])
    for key in ("train", "dev"):
        validate_rows(cohort[key], config, has_folds=key == "train")
    if {row["pixel_sha256"] for row in cohort["train"]} & {row["pixel_sha256"] for row in cohort["dev"]}:
        raise ValueError("Train and development pixels overlap")
    stamp = signature({
        "config_sha256": file_digest(config_path), "intake_sha256": file_digest(data / "intake.json"),
        "checkpoint_manifest_sha256": file_digest(ROOT / "checkpoints" / "manifest.json"),
        "smoke": smoke, "torch_version": str(torch.__version__), "device": str(device),
    })
    experiment_output.mkdir(parents=True, exist_ok=True)
    protocol = {"signature": stamp, "config": config, "config_sha256": file_digest(config_path)}
    protocol_path = experiment_output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("The experiment protocol changed; use a new output directory")
    if not protocol_path.exists():
        write_json(protocol_path, protocol)
    results = {}
    for member in config["members"]:
        directories = {seed: experiment_output / "runs" / member / str(seed) for seed in parameters["seeds"]}
        if all((directory / "result.pt").is_file() for directory in directories.values()):
            for seed, directory in directories.items():
                results[member, seed] = load_bundle(directory / "result.pt", stamp)
            continue
        model, features, activations = representations(member, cohort["train"] + cohort["dev"], config, device)
        for seed, directory in directories.items():
            results[member, seed] = train_seed(directory, stamp, member, model, features, activations, cohort,
                                                rules, seed, config)
            write_json(experiment_output / "progress.json", {
                "status": "running_development", "complete_member_seed_pairs": len(results),
                "expected_member_seed_pairs": len(config["members"]) * len(parameters["seeds"]),
                "last_member": member, "last_seed": seed, "test_status": "sealed",
            })
        del model, features, activations
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report, probabilities = select_development(results, cohort, config, stamp, intake)
    report["smoke"] = smoke
    report["cohort_counts"] = {**report["cohort_counts"], **{key: len(rows) for key, rows in cohort.items()}}
    write_json(experiment_output / "dev_probabilities.json", probabilities)
    write_json(experiment_output / "development.json", report)
    if not smoke:
        lock = {
            "signature": stamp, "development_sha256": file_digest(experiment_output / "development.json"),
            "test_manifest_sha256": report["test_manifest_sha256"], "selected_seed": report["test_seed"],
            "reference": report["frozen_B_reference"], "selected_variant": report["selected_B_variant"],
            "prespecified_variants": report["test_variants_prespecified"],
        }
        lock_path = experiment_output / "test_lock.json"
        if lock_path.is_file() and read_json(lock_path) != lock:
            raise ValueError("The existing test lock differs from the development results")
        if not lock_path.exists():
            write_json(lock_path, lock)
    write_json(experiment_output / "progress.json", {"status": "development_complete", "test_status": "sealed"})
    say(f"{'smoke' if smoke else 'formal'} development verified | test remains sealed")


def evaluate_test(output, config, config_path, device):
    formal = output / "formal"
    lock = read_json(formal / "test_lock.json")
    protocol = read_json(formal / "protocol.json")
    if protocol["config"] != config or protocol["config_sha256"] != file_digest(config_path):
        raise ValueError("Test configuration differs from the locked development configuration")
    if file_digest(formal / "development.json") != lock["development_sha256"]:
        raise ValueError("Development selection changed after test lock")
    if protocol["signature"] != lock["signature"] or lock["prespecified_variants"] != list(VARIANTS):
        raise ValueError("Invalid locked test protocol")
    intake = verify_inputs(output, ("sealed_test.json", "rules.json"))
    if intake["hashes"]["sealed_test.json"] != lock["test_manifest_sha256"]:
        raise ValueError("Test cohort changed after development selection")
    destination = formal / "test.json"
    if destination.is_file():
        saved = read_json(destination)
        if saved["lock"] != lock or file_digest(formal / "test_probabilities.json") != saved["prediction_sha256"]:
            raise ValueError("Saved test results differ from the locked evaluation")
        say("Existing locked test results verified")
        return
    rows = read_json(output / "data" / "sealed_test.json")
    validate_rows(rows, config, has_folds=False)
    rules = read_json(output / "data" / "rules.json")
    predictions = {variant: {} for variant in VARIANTS}
    for member in config["members"]:
        run = formal / "runs" / member / str(lock["selected_seed"])
        full = load_bundle(run / "full.pt", lock["signature"])
        results = load_bundle(run / "result.pt", lock["signature"])
        model, features, activations = representations(member, rows, config, device)
        tail = training.EncoderTail(member, model.backbone, copy=True)
        tail.block.load_state_dict(full["partial"]["tail"]["block"], strict=True)
        tail.projection.load_state_dict(full["partial"]["tail"]["projection"], strict=True)
        batch = config["training"]["image_batch_size"]
        phenotype = {}
        for group, source, suffix in (("frozen", features, None), ("partial", activations, tail)):
            head = torch.nn.Linear(features.shape[1], len(config["phenotypes"])).to(source.device)
            head.load_state_dict(full[group]["head"], strict=True)
            phenotype[group] = training.phenotype_probabilities(head, source, batch, suffix)
        for variant, (group, use_rules) in VARIANTS.items():
            inputs = training.constitution_inputs(phenotype[group].to(features.device), rules, config["classes"], use_rules)
            predictions[variant][member] = training.predict_constitution(results["variants"][variant]["parameters"], inputs)
        del model, features, activations, tail
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = {key: summarize_members(values, rows, config["classes"], config["members"])
               for key, values in predictions.items()}
    classes, bootstrap = config["classes"], config["bootstrap"]
    contrasts = {
        "ensemble_gain_frozen_B": paired_delta(
            summary["frozen_B"]["ensemble"], summary["frozen_B"][lock["reference"]], rows, classes, bootstrap),
        "rules_gain_frozen": paired_delta(
            summary["frozen_B"]["ensemble"], summary["frozen_A"]["ensemble"], rows, classes, bootstrap),
        "partial_gain_B": paired_delta(
            summary["partial_B"]["ensemble"], summary["frozen_B"]["ensemble"], rows, classes, bootstrap),
    }
    probability_path = formal / "test_probabilities.json"
    write_json(probability_path, [
        {"seed": lock["selected_seed"], "variant": variant, "model": member, "sample_id": row["sample_id"],
         "target": row["target"], "probabilities": probability}
        for variant, members in summary.items() for member, info in members.items()
        for row, probability in zip(rows, info["probabilities"], strict=True)
    ])
    write_json(destination, {
        "status": "test_complete", "lock": lock, "scope": intake["test_label"], "samples": len(rows),
        "classes": classes, "prediction_sha256": file_digest(probability_path), "contrasts": contrasts,
        "metrics": {variant: {member: entry["metrics"] for member, entry in values.items()}
                    for variant, values in summary.items()},
        "external_chain_verified": intake["external_chain_verified"],
        "rule_origin_independence": intake["rule_origin_independence"],
        "reference_label_independence": intake["reference_label_independence"],
    })
    write_json(formal / "progress.json", {"status": "test_complete", "test_status": "opened_and_evaluated_after_lock"})
    say(f"Locked constitution holdout evaluated on {len(rows)} images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "smoke", "development", "test"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "constitution_ensemble_v1.yaml")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = ROOT / config["output_dir"]
    if args.stage == "prepare":
        result = prepare_cohort(config, ROOT)
        say(f"Cohort frozen: {result['counts']}; exclusions {result['exclusion_counts']}")
        return
    device = torch.device(config["training"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Configured CUDA is unavailable")
    torch.set_num_threads(config["training"]["cpu_threads"])
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.deterministic = True
    if args.stage == "test":
        evaluate_test(output, config, config_path, device)
    else:
        development(output, config, config_path, args.stage == "smoke", device)


if __name__ == "__main__":
    main()
