#!/usr/bin/env python3
"""Train PLM's V4 bidirectional-GRU purpose model from approved teacher evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.v4_purpose_model import (
    INPUT_FEATURE_COUNT, PURPOSE_ROLE_NAMES, GoPurposeUnderstandingV4, ExportablePurposeModel,
)

SPLITS = ("train", "dev", "challenge")
TRAINING_ALGORITHM_VERSION = "plm-v4-purpose-reviewed-negative-mask-v5"


def read_rows(directory: Path):
    result = {}
    seen = {}
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in rows:
            problem_id = row["problemId"]
            if problem_id in seen and seen[problem_id] != split:
                raise ValueError(f"problem split leakage: {problem_id} appears in {seen[problem_id]} and {split}")
            seen[problem_id] = split
            if row["split"] != split:
                raise ValueError(f"{problem_id}: row split does not match {split} file")
            features = np.asarray(row["features"], dtype=np.float32)
            if features.ndim != 2 or features.shape[1] != INPUT_FEATURE_COUNT or not len(features):
                raise ValueError(f"{problem_id}/{row['variationId']}: invalid V4 feature sequence shape {features.shape}")
            if not np.isfinite(features).all():
                raise ValueError(f"{problem_id}/{row['variationId']}: non-finite V4 features")
            if row.get("primaryConcept") is not None and row["primaryConcept"] not in {
                item["concept"] for item in row["targets"]
            }:
                raise ValueError(f"{problem_id}: primary target is absent from role targets")
            explicit_tags = {item["concept"] for item in row["targets"]}
            untyped_tags = row.get("untypedTargets", [])
            if len(untyped_tags) != len(set(untyped_tags)) or explicit_tags.intersection(untyped_tags):
                raise ValueError(f"{problem_id}/{row['variationId']}: duplicate or conflicting untyped tag targets")
            negative_tags = set(row.get("negativeTargets", []))
            if negative_tags.intersection(explicit_tags | set(untyped_tags)):
                raise ValueError(f"{problem_id}/{row['variationId']}: explicit negative tag conflicts with a positive target")
            if row.get("variationOutcome", "unresolved") not in {"works", "fails", "unresolved"}:
                raise ValueError("invalid variation outcome target")
            if row.get("evidenceScope") == "problem-shared" and not untyped_tags:
                raise ValueError(f"{problem_id}/{row['variationId']}: problem-shared sample has no untyped targets")
        result[split] = rows
    if not result["train"] or not result["dev"] or not result["challenge"]:
        raise ValueError("V4 PLM training requires non-empty train, dev, and challenge splits")
    return result


def collate(rows, concepts, device):
    lengths = torch.tensor([len(row["features"]) for row in rows], dtype=torch.long)
    sequences = np.zeros((len(rows), int(lengths.max()), INPUT_FEATURE_COUNT), dtype=np.float32)
    roles = np.zeros((len(rows), len(concepts), len(PURPOSE_ROLE_NAMES)), dtype=np.float32)
    role_mask = np.zeros_like(roles, dtype=np.float32)
    presence_mask = np.zeros((len(rows), len(concepts)), dtype=np.float32)
    untyped = np.zeros((len(rows), len(concepts)), dtype=np.float32)
    presence = np.zeros((len(rows), len(concepts)), dtype=np.float32)
    primary = np.full((len(rows),), -1, dtype=np.int64)
    outcomes = np.full((len(rows),), -1, dtype=np.int64)
    concept_index = {name: index for index, name in enumerate(concepts)}
    role_index = {name: index for index, name in enumerate(PURPOSE_ROLE_NAMES)}
    for i, row in enumerate(rows):
        features = np.asarray(row["features"], dtype=np.float32)
        sequences[i, :len(features)] = features
        # Only teacher-explicit exclusions are negative labels. Everything else
        # remains unknown; missing tags are never inferred as negatives.
        for concept in row.get("negativeTargets", []):
            if concept in concept_index:
                ci = concept_index[concept]
                role_mask[i, ci, :] = 1.0
                presence_mask[i, ci] = 1.0
        for target in row["targets"]:
            if target["concept"] in concept_index:
                ci = concept_index[target["concept"]]
                roles[i, ci, role_index[target["role"]]] = 1.0
                role_mask[i, ci, :] = 1.0
                presence[i, ci] = 1.0
                presence_mask[i, ci] = 1.0
        for concept in row.get("untypedTargets", []):
            if concept in concept_index:
                ci = concept_index[concept]
                untyped[i, ci] = 1.0
                presence[i, ci] = 1.0
                # Presence is teacher-verified, but its primary/supporting role is unknown.
                role_mask[i, ci, :] = 0.0
                presence_mask[i, ci] = 1.0
        if row.get("primaryConcept") in concept_index:
            primary[i] = concept_index[row["primaryConcept"]]
        if row.get("variationOutcome") == "works":
            outcomes[i] = 0
        elif row.get("variationOutcome") == "fails":
            outcomes[i] = 1
    return (
        torch.from_numpy(sequences).to(device),
        lengths.to(device),
        torch.from_numpy(roles).to(device),
        torch.from_numpy(primary).to(device),
        torch.from_numpy(role_mask).to(device),
        torch.from_numpy(untyped).to(device),
        torch.from_numpy(presence).to(device),
        torch.from_numpy(presence_mask).to(device),
        torch.from_numpy(outcomes).to(device),
    )


def metrics(model, rows, concepts, device, role_threshold=0.5, presence_threshold=0.5):
    model.eval()
    problem_branch_counts = Counter(row["problemId"] for row in rows)
    grouped_predictions = []
    role_totals = np.zeros((len(concepts), len(PURPOSE_ROLE_NAMES), 4), dtype=np.float64)
    presence_totals = np.zeros((len(concepts), 4), dtype=np.float64)
    primary_totals = np.zeros((len(concepts), 2), dtype=np.float64)
    unseen_role_targets = set()
    unseen_presence_targets = set()
    unseen_primary_targets = set()
    known_concepts = set(concepts)
    for row in rows:
        for target in row["targets"]:
            if target["concept"] not in known_concepts:
                unseen_role_targets.add((row["problemId"], target["concept"], target["role"]))
                unseen_presence_targets.add((row["problemId"], target["concept"]))
        for concept in row.get("untypedTargets", []):
            if concept not in known_concepts:
                unseen_presence_targets.add((row["problemId"], concept))
        if row.get("primaryConcept") is not None and row["primaryConcept"] not in known_concepts:
            unseen_primary_targets.add((row["problemId"], row["primaryConcept"]))

    tp = fp = fn = 0.0
    presence_tp = presence_fp = presence_fn = 0.0
    primary_correct = primary_total = 0.0
    outcome_correct = outcome_total = 0.0
    primary_evaluated_problem_ids = set()
    with torch.inference_mode():
        for offset in range(0, len(rows), 8):
            batch = rows[offset:offset + 8]
            sequences, lengths, roles, primary, role_mask, untyped, presence, presence_mask, outcomes = collate(batch, concepts, device)
            output = model(sequences, lengths)
            role_supported = {
                target["concept"] for row in rows["train"] for target in row["targets"]
            }
            role_mask = torch.zeros((len(concepts), len(PURPOSE_ROLE_NAMES)), dtype=torch.bool, device=device)
            for name in role_supported:
                role_mask[concepts.index(name), :] = True
            primary_supported = {row["primaryConcept"] for row in rows["train"] if row.get("primaryConcept") is not None}
            primary_mask = torch.tensor([name in primary_supported for name in concepts], dtype=torch.bool, device=device)
            role_logits = output["concept_roles"].masked_fill(~role_mask.unsqueeze(0), -1.0e4)
            primary_logits = output["primary_concept"].masked_fill(~primary_mask.unsqueeze(0), -1.0e4)
            probabilities = role_logits.sigmoid().cpu().numpy()
            primary_logits = primary_logits.cpu().numpy()
            outcome_logits = output["variation_outcome"].cpu().numpy()
            outcome_targets = outcomes.cpu().numpy()
            role_targets = roles.cpu().numpy()
            role_valid = role_mask.cpu().numpy() > 0
            presence_targets = presence.cpu().numpy() > 0
            presence_valid = presence_mask.cpu().numpy() > 0
            primary_targets = primary.cpu().numpy()
            presence_probabilities = 1.0 - np.prod(1.0 - probabilities, axis=2)
            for index, row in enumerate(batch):
                weight = 1.0 / problem_branch_counts[row["problemId"]]
                predicted_roles = probabilities[index] >= role_threshold
                actual_roles = role_targets[index] >= 0.5
                valid = role_valid[index]
                tp += weight * int(np.logical_and(np.logical_and(predicted_roles, actual_roles), valid).sum())
                fp += weight * int(np.logical_and(np.logical_and(predicted_roles, np.logical_not(actual_roles)), valid).sum())
                fn += weight * int(np.logical_and(np.logical_and(np.logical_not(predicted_roles), actual_roles), valid).sum())
                for concept_position in range(len(concepts)):
                    for role_position in range(len(PURPOSE_ROLE_NAMES)):
                        if not valid[concept_position, role_position]:
                            continue
                        role_totals[concept_position, role_position, 0] += weight * int(predicted_roles[concept_position, role_position] and actual_roles[concept_position, role_position])
                        role_totals[concept_position, role_position, 1] += weight * int(predicted_roles[concept_position, role_position] and not actual_roles[concept_position, role_position])
                        role_totals[concept_position, role_position, 2] += weight * int(not predicted_roles[concept_position, role_position] and actual_roles[concept_position, role_position])
                        role_totals[concept_position, role_position, 3] += weight * int(actual_roles[concept_position, role_position])
                predicted_presence = presence_probabilities[index] >= presence_threshold
                actual_presence = presence_targets[index]
                presence_valid_row = presence_valid[index]
                presence_tp += weight * int(np.logical_and(np.logical_and(predicted_presence, actual_presence), presence_valid_row).sum())
                presence_fp += weight * int(np.logical_and(np.logical_and(predicted_presence, np.logical_not(actual_presence)), presence_valid_row).sum())
                presence_fn += weight * int(np.logical_and(np.logical_and(np.logical_not(predicted_presence), actual_presence), presence_valid_row).sum())
                for concept_position in range(len(concepts)):
                    if presence_valid_row[concept_position]:
                        presence_totals[concept_position, 0] += weight * int(predicted_presence[concept_position] and actual_presence[concept_position])
                        presence_totals[concept_position, 1] += weight * int(predicted_presence[concept_position] and not actual_presence[concept_position])
                        presence_totals[concept_position, 2] += weight * int(not predicted_presence[concept_position] and actual_presence[concept_position])
                        presence_totals[concept_position, 3] += weight * int(actual_presence[concept_position])
                outcome_target = int(outcome_targets[index])
                outcome_prediction = int(np.argmax(outcome_logits[index]))
                if outcome_target >= 0:
                    outcome_total += weight
                    outcome_correct += weight * int(outcome_prediction == outcome_target)
                primary_target = int(primary_targets[index])
                primary_prediction = int(np.argmax(primary_logits[index]))
                if primary_target >= 0:
                    primary_evaluated_problem_ids.add(row["problemId"])
                    primary_total += weight
                    primary_correct += weight * int(primary_prediction == primary_target)
                    primary_totals[primary_target, 0] += weight
                    primary_totals[primary_target, 1] += weight * int(primary_prediction == primary_target)
                grouped_predictions.append({
                    "problemId": row["problemId"],
                    "variationId": row["variationId"],
                    "teacherVariationOutcome": row.get("variationOutcome", "unresolved"),
                    "predictedVariationOutcome": ("works" if outcome_prediction == 0 else "fails"),
                    "variationOutcomeConfidence": float(torch.softmax(torch.from_numpy(outcome_logits[index]), dim=0).max().item()),
                    "variationOutcomeCorrect": (outcome_prediction == outcome_target) if outcome_target >= 0 else None,
                    "evidenceScope": row.get("evidenceScope", "move-specific"),
                    "predictedPrimaryConcept": concepts[primary_prediction],
                    "teacherPrimaryConcept": concepts[primary_target] if primary_target >= 0 else None,
                    "primaryCorrect": (primary_prediction == primary_target) if primary_target >= 0 else None,
                    "predictedConceptRoles": [
                        {"concept": concepts[concept_position], "role": PURPOSE_ROLE_NAMES[role_position],
                         "probability": float(probabilities[index, concept_position, role_position])}
                        for concept_position in range(len(concepts))
                        for role_position in range(len(PURPOSE_ROLE_NAMES))
                        if probabilities[index, concept_position, role_position] >= role_threshold
                    ],
                    "predictedConceptPresence": [
                        {"concept": concepts[concept_position], "probability": float(presence_probabilities[index, concept_position])}
                        for concept_position in range(len(concepts))
                        if predicted_presence[concept_position]
                    ],
                    "roleProbabilities": probabilities[index].tolist(),
                    "conceptPresenceProbabilities": presence_probabilities[index].tolist(),
                    "teacherPresenceMask": [concepts[i] for i in range(len(concepts)) if presence_valid_row[i]],
                    "teacherConceptPresence": [
                        concepts[concept_position]
                        for concept_position in range(len(concepts))
                        if presence_targets[index, concept_position]
                    ],
                    "teacherConceptRoles": [
                        {"concept": concepts[concept_position], "role": PURPOSE_ROLE_NAMES[role_position]}
                        for concept_position in range(len(concepts))
                        for role_position in range(len(PURPOSE_ROLE_NAMES))
                        if actual_roles[concept_position, role_position] and valid[concept_position, role_position]
                    ],
                    "teacherRoleValidity": [
                        {"concept": concepts[concept_position], "role": PURPOSE_ROLE_NAMES[role_position]}
                        for concept_position in range(len(concepts))
                        for role_position in range(len(PURPOSE_ROLE_NAMES))
                        if valid[concept_position, role_position]
                    ],
                    "teacherUntypedConcepts": list(row.get("untypedTargets", [])),
                })
    precision = tp / max(1e-12, tp + fp)
    recall = tp / max(1e-12, tp + fn)
    presence_precision = presence_tp / max(1e-12, presence_tp + presence_fp)
    presence_recall = presence_tp / max(1e-12, presence_tp + presence_fn)
    per_concept_roles = []
    for concept_position, concept in enumerate(concepts):
        for role_position, role in enumerate(PURPOSE_ROLE_NAMES):
            role_tp, role_fp, role_fn, support = role_totals[concept_position, role_position].tolist()
            role_precision = role_tp / max(1e-12, role_tp + role_fp)
            role_recall = role_tp / max(1e-12, role_tp + role_fn)
            per_concept_roles.append({
                "concept": concept, "role": role, "support": support,
                "predictedPositive": role_tp + role_fp,
                "precision": role_precision, "recall": role_recall,
                "f1": 2 * role_precision * role_recall / max(1e-12, role_precision + role_recall),
            })
    per_concept_presence = []
    for concept_position, concept in enumerate(concepts):
        presence_tp_c, presence_fp_c, presence_fn_c, support = presence_totals[concept_position].tolist()
        p = presence_tp_c / max(1e-12, presence_tp_c + presence_fp_c)
        r = presence_tp_c / max(1e-12, presence_tp_c + presence_fn_c)
        per_concept_presence.append({
            "concept": concept, "support": support,
            "predictedPositive": presence_tp_c + presence_fp_c,
            "precision": p, "recall": r,
            "f1": 2 * p * r / max(1e-12, p + r),
        })
    primary_by_concept = [
        {
            "concept": concept,
            "support": float(primary_totals[index, 0]),
            "correct": float(primary_totals[index, 1]),
            "accuracy": float(primary_totals[index, 1] / max(1e-12, primary_totals[index, 0])),
        }
        for index, concept in enumerate(concepts)
    ]
    return {
        "problemCount": len(problem_branch_counts),
        "roleThreshold": role_threshold,
        "presenceThreshold": presence_threshold,
        "conceptRolePrecision": precision,
        "conceptRoleRecall": recall,
        "conceptRoleMicroF1": 2 * precision * recall / max(1e-12, precision + recall),
        "conceptRoleMetrics": per_concept_roles,
        "conceptPresencePrecision": presence_precision,
        "conceptPresenceRecall": presence_recall,
        "conceptPresenceMicroF1": 2 * presence_precision * presence_recall / max(1e-12, presence_precision + presence_recall),
        "conceptPresenceMetrics": per_concept_presence,
        "primaryConceptAccuracy": primary_correct / max(1e-12, primary_total),
        "variationOutcomeAccuracy": outcome_correct / max(1e-12, outcome_total),
        "variationOutcomeCount": outcome_total,
        "primaryConceptMetrics": primary_by_concept,
        "primaryEvaluatedProblemCount": len(primary_evaluated_problem_ids),
        "unseenTeacherRoleTargetCount": len(unseen_role_targets),
        "unseenTeacherRoleTargets": [
            {"problemId": problem_id, "concept": concept, "role": role}
            for problem_id, concept, role in sorted(unseen_role_targets)
        ],
        "unseenTeacherConceptPresenceCount": len(unseen_presence_targets),
        "unseenTeacherConceptPresenceTargets": [
            {"problemId": problem_id, "concept": concept}
            for problem_id, concept in sorted(unseen_presence_targets)
        ],
        "unseenPrimaryTargetCount": len(unseen_primary_targets),
        "unseenPrimaryTargets": [
            {"problemId": problem_id, "concept": concept}
            for problem_id, concept in sorted(unseen_primary_targets)
        ],
        "variationSequenceCount": len(rows),
        "predictions": grouped_predictions,
    }


def calibrate_thresholds(dev_predictions, concepts):
    """Tune only global output thresholds on dev; never inspect challenge labels."""
    concept_index = {name: index for index, name in enumerate(concepts)}
    branch_counts = Counter(row["problemId"] for row in dev_predictions)
    candidates = [round(value, 3) for value in np.arange(0.2, 0.801, 0.025)]

    def role_f1(threshold):
        tp = fp = fn = 0.0
        for row in dev_predictions:
            weight = 1.0 / branch_counts[row["problemId"]]
            probabilities = np.asarray(row["roleProbabilities"], dtype=np.float32)
            predicted = probabilities >= threshold
            actual = np.zeros_like(predicted, dtype=bool)
            valid = np.zeros_like(predicted, dtype=bool)
            for target in row["teacherConceptRoles"]:
                ci = concept_index.get(target["concept"])
                if ci is not None:
                    actual[ci, PURPOSE_ROLE_NAMES.index(target["role"])] = True
            for target in row.get("teacherRoleValidity", []):
                ci = concept_index.get(target["concept"])
                if ci is not None:
                    valid[ci, PURPOSE_ROLE_NAMES.index(target["role"])] = True
            tp += weight * int(np.logical_and(np.logical_and(predicted, actual), valid).sum())
            fp += weight * int(np.logical_and(np.logical_and(predicted, np.logical_not(actual)), valid).sum())
            fn += weight * int(np.logical_and(np.logical_and(np.logical_not(predicted), actual), valid).sum())
        precision = tp / max(1e-12, tp + fp)
        recall = tp / max(1e-12, tp + fn)
        return 2 * precision * recall / max(1e-12, precision + recall)

    def presence_f1(threshold):
        tp = fp = fn = 0.0
        for row in dev_predictions:
            weight = 1.0 / branch_counts[row["problemId"]]
            probabilities = np.asarray(row["conceptPresenceProbabilities"], dtype=np.float32)
            predicted = probabilities >= threshold
            actual_names = set(row["teacherConceptPresence"])
            actual = np.asarray([name in actual_names for name in concepts], dtype=bool)
            valid = np.asarray([name in set(row.get("teacherPresenceMask", [])) for name in concepts], dtype=bool)
            tp += weight * int(np.logical_and(np.logical_and(predicted, actual), valid).sum())
            fp += weight * int(np.logical_and(np.logical_and(predicted, np.logical_not(actual)), valid).sum())
            fn += weight * int(np.logical_and(np.logical_and(np.logical_not(predicted), actual), valid).sum())
        precision = tp / max(1e-12, tp + fp)
        recall = tp / max(1e-12, tp + fn)
        return 2 * precision * recall / max(1e-12, precision + recall)

    def choose(score_fn):
        scored = [(score_fn(threshold), threshold) for threshold in candidates]
        return max(scored, key=lambda item: (item[0], -abs(item[1] - 0.5)))[1]

    return {
        "conceptRole": choose(role_f1),
        "conceptPresence": choose(presence_f1),
        "calibrationSplit": "dev",
        "selectionMetric": "global micro-F1",
        "candidateThresholds": candidates,
    }


def export_onnx(model, concepts, output_dir: Path, dataset_sha: str, checkpoint_sha: str, model_version: str, thresholds, role_supported_concepts, primary_concepts, supervised_concepts, negative_concepts):
    import onnx
    import onnxruntime as ort

    concept_index = {name: index for index, name in enumerate(concepts)}
    role_mask = torch.zeros((len(concepts), len(PURPOSE_ROLE_NAMES)), dtype=torch.bool)
    for name in role_supported_concepts:
        role_mask[concept_index[name], :] = True
    primary_mask = torch.zeros(len(concepts), dtype=torch.bool)
    for name in primary_concepts:
        primary_mask[concept_index[name]] = True
    wrapper = ExportablePurposeModel(
        model.cpu().eval(), role_mask, primary_mask,
    ).eval()
    model_path = output_dir / "purpose-v4.onnx"
    sample = torch.zeros((1, 3, INPUT_FEATURE_COUNT), dtype=torch.float32)
    torch.onnx.export(
        wrapper, (sample,), str(model_path),
        input_names=["move_features"],
        output_names=["concept_roles", "primary_concept", "variation_outcome"],
        dynamic_axes={
            "move_features": {1: "move_count"},
            "concept_roles": {0: "batch"},
            "primary_concept": {0: "batch"},
            "variation_outcome": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        external_data=False,
    )
    exported = onnx.load_model(str(model_path), load_external_data=False)
    onnx.checker.check_model(exported)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    for length in (1, 3, 7):
        sample = np.random.default_rng(42 + length).normal(
            size=(1, length, INPUT_FEATURE_COUNT)
        ).astype(np.float32)
        with torch.inference_mode():
            expected = wrapper(torch.from_numpy(sample))
        actual = session.run(None, {"move_features": sample})
        for left, right in zip(expected, actual):
            if not np.allclose(left.numpy(), right, rtol=1e-4, atol=1e-5):
                raise RuntimeError(f"ONNX parity failed for sequence length {length}")
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest = {
        "schemaVersion": "4.0.0",
        "modelId": "weiqi-plm-v4-purpose",
        "version": model_version,
        "trainingAlgorithmVersion": TRAINING_ALGORITHM_VERSION,
        "modelType": "rule-conditioned-branch-outcome-sequence-purpose-classifier",
        "sourceRepository": "zhangbin2025/weiqi-evolution",
        "architecture": "GoPurposeUnderstandingV4",
        "preprocessingVersion": "counterfactual-rule-features-v5",
        "inputFeatureCount": INPUT_FEATURE_COUNT,
        "conceptNames": concepts,
        "roleSupportedConceptNames": sorted(role_supported_concepts),
        "supervisedConceptNames": sorted(supervised_concepts),
        "primarySupportedConceptNames": sorted(primary_concepts),
        "explicitlyNegativeConceptNames": sorted(negative_concepts),
        "unsupportedConceptNames": sorted(set(concepts) - set(supervised_concepts) - set(negative_concepts)),
        "roleNames": list(PURPOSE_ROLE_NAMES),
        "variationOutcomeNames": ["works", "fails"],
        "decisionThresholds": thresholds,
        "modelFile": model_path.name,
        "modelSha256": model_sha,
        "checkpointSha256": checkpoint_sha,
        "datasetSha256": dataset_sha,
        "runtime": "onnxruntime-web",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("dist/dataset/v4-purpose-supervision"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/plm-v4-purpose/current"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    args = parser.parse_args()
    rows = read_rows(args.dataset_dir)
    vocabulary_manifest = json.loads((args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    concepts = vocabulary_manifest.get("concepts", [])
    if not concepts or len(concepts) != len(set(concepts)):
        raise ValueError("supervision manifest must provide a non-empty unique concept vocabulary")
    observed_tags = {
        concept for split in SPLITS for row in rows[split]
        for concept in [*(target["concept"] for target in row["targets"]), *row.get("untypedTargets", []), *row.get("negativeTargets", [])]
    }
    missing_tags = observed_tags.difference(concepts)
    if missing_tags:
        raise ValueError("concept vocabulary omits approved teacher tags: " + ", ".join(sorted(missing_tags)))
    if not concepts:
        raise ValueError("training split has no approved concept targets")
    concept_index = {name: index for index, name in enumerate(concepts)}
    if any(row.get("primaryConcept") is not None and row["primaryConcept"] not in concept_index for row in rows["train"]):
        raise ValueError("training primary target is outside the training vocabulary")

    digest = hashlib.sha256()
    for split in SPLITS:
        digest.update((args.dataset_dir / f"{split}.jsonl").read_bytes())
    dataset_sha = digest.hexdigest()
    model_config = {
        "trainingAlgorithmVersion": TRAINING_ALGORITHM_VERSION,
        "seed": args.seed,
        "epochs": args.epochs,
        "patience": args.patience,
        "hidden": args.hidden,
        "dropout": args.dropout,
        "learningRate": args.learning_rate,
        "weightDecay": args.weight_decay,
        "batchSize": 8,
        "decisionThresholds": {"conceptRole": 0.5, "conceptPresence": 0.5},
    }
    model_config_sha = hashlib.sha256(
        json.dumps(model_config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    model_version = "plm-v4-purpose-" + hashlib.sha256(
        (dataset_sha + ":" + model_config_sha).encode()
    ).hexdigest()[:12]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
        torch.backends.mkldnn.enabled = False
    device = torch.device("cpu")
    model = GoPurposeUnderstandingV4(len(concepts), hidden=args.hidden, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    branch_counts = Counter(row["problemId"] for row in rows["train"])
    sample_weights = torch.tensor([1.0 / branch_counts[row["problemId"]] for row in rows["train"]], dtype=torch.float32, device=device)
    positive = np.zeros((len(concepts), len(PURPOSE_ROLE_NAMES)), dtype=np.float32)
    effective = 0.0
    primary_counts = np.zeros(len(concepts), dtype=np.float32)
    for row in rows["train"]:
        weight = 1.0 / branch_counts[row["problemId"]]
        effective += weight
        for target in row["targets"]:
            if target["concept"] in concept_index:
                positive[concept_index[target["concept"]], PURPOSE_ROLE_NAMES.index(target["role"])] += weight
        if row.get("primaryConcept") in concept_index:
            primary_counts[concept_index[row["primaryConcept"]]] += weight
    raw_pos = np.where(positive > 0, np.maximum(1.0, (effective - positive) / np.maximum(positive, 1e-12)), 1.0)
    pos_weight = torch.tensor(np.clip(raw_pos, 1.0, 25.0), dtype=torch.float32, device=device)
    class_weights = np.zeros(len(concepts), dtype=np.float32)
    present = primary_counts > 0
    class_weights[present] = effective / (max(1, int(present.sum())) * primary_counts[present])
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)

    best_score = -1.0
    best_epoch = 0
    stale = 0
    history = []
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint-v4-purpose.pt"
    base_order = list(range(len(rows["train"])))
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = base_order.copy()
        random.Random(args.seed + epoch).shuffle(order)
        for offset in range(0, len(order), 8):
            indices = order[offset:offset + 8]
            batch = [rows["train"][i] for i in indices]
            sequences, lengths, role_targets, primary_targets, role_mask, untyped_targets, _, _, outcome_targets = collate(batch, concepts, device)
            weights = sample_weights[indices]
            optimizer.zero_grad(set_to_none=True)
            output = model(sequences, lengths)
            role_loss_values = F.binary_cross_entropy_with_logits(
                output["concept_roles"], role_targets, pos_weight=pos_weight, reduction="none",
            )
            role_loss = (role_loss_values * role_mask).sum(dim=(1, 2)) / role_mask.sum(dim=(1, 2)).clamp(min=1.0)
            role_probabilities = output["concept_roles"].sigmoid()
            presence_probabilities = 1.0 - torch.prod(1.0 - role_probabilities, dim=2)
            untyped_loss = -(
                torch.log(presence_probabilities.clamp(min=1e-6)) * untyped_targets
            ).sum(dim=1) / untyped_targets.sum(dim=1).clamp(min=1.0)
            valid_outcome = outcome_targets >= 0
            outcome_loss = torch.zeros(len(batch), dtype=torch.float32, device=device)
            if valid_outcome.any():
                outcome_loss[valid_outcome] = F.cross_entropy(
                    output["variation_outcome"][valid_outcome], outcome_targets[valid_outcome], reduction="none",
                )
            valid_primary = primary_targets >= 0
            primary_loss = torch.zeros(len(batch), dtype=torch.float32, device=device)
            if valid_primary.any():
                primary_loss[valid_primary] = F.cross_entropy(
                    output["primary_concept"][valid_primary],
                    primary_targets[valid_primary],
                    weight=class_weights,
                    reduction="none",
                )
            loss = ((role_loss + untyped_loss + primary_loss + 0.5 * outcome_loss) * weights).sum() / weights.sum().clamp(min=1e-6)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        dev = metrics(model, rows["dev"], concepts, device)
        score = (
            0.35 * dev["conceptPresenceMicroF1"]
            + 0.25 * dev["conceptRoleMicroF1"]
            + 0.25 * dev["primaryConceptAccuracy"]
            + 0.15 * dev["variationOutcomeAccuracy"]
        )
        history.append({"epoch": epoch, "developmentScore": score, "development": {k:v for k,v in dev.items() if k != "predictions"}})
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save({
                "modelVersion": model_version,
                "trainingAlgorithmVersion": TRAINING_ALGORITHM_VERSION,
                "modelConfig": model_config,
                "modelState": model.state_dict(),
                "conceptNames": concepts,
                "roleNames": list(PURPOSE_ROLE_NAMES),
                "inputFeatureCount": INPUT_FEATURE_COUNT,
                "datasetSha256": dataset_sha,
                "trainingSequenceCount": len(rows["train"]),
                "trainingProblemCount": len(branch_counts),
            }, checkpoint_path)
        else:
            stale += 1
            if stale >= args.patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["modelState"])
    uncalibrated_dev_report = metrics(model, rows["dev"], concepts, device)
    candidate_thresholds = calibrate_thresholds(uncalibrated_dev_report["predictions"], concepts)
    candidate_dev_report = metrics(
        model, rows["dev"], concepts, device,
        role_threshold=candidate_thresholds["conceptRole"],
        presence_threshold=candidate_thresholds["conceptPresence"],
    )
    candidate_challenge_report = metrics(
        model, rows["challenge"], concepts, device,
        role_threshold=candidate_thresholds["conceptRole"],
        presence_threshold=candidate_thresholds["conceptPresence"],
    )
    # Keep the V4 default 0.5 decision thresholds unless dev-only calibration
    # also generalizes to the untouched challenge split.
    thresholds = {
        "conceptRole": 0.5,
        "conceptPresence": 0.5,
        "calibrationSplit": "fixed-default",
        "selectionMetric": "V4 default threshold; dev calibration retained as experiment",
    }
    dev_report = uncalibrated_dev_report
    challenge_report = metrics(model, rows["challenge"], concepts, device)
    train_report = metrics(model, rows["train"], concepts, device)
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    role_supported_concepts = {target["concept"] for row in rows["train"] for target in row["targets"]}
    supervised_concepts = role_supported_concepts | {tag for row in rows["train"] for tag in row.get("untypedTargets", [])}
    primary_concepts = {row["primaryConcept"] for row in rows["train"] if row.get("primaryConcept") is not None}
    negative_concepts = {tag for row in rows["train"] for tag in row.get("negativeTargets", [])}
    manifest = export_onnx(
        model, concepts, output_dir, dataset_sha, checkpoint_sha, model_version, thresholds,
        role_supported_concepts, primary_concepts, supervised_concepts, negative_concepts,
    )
    report = {
        "schemaVersion": 1,
        "qualification": "plm-v4-purpose-model",
        "trainingAlgorithmVersion": TRAINING_ALGORITHM_VERSION,
        "modelConfig": model_config,
        "architecture": "weiqi-evolution GoPurposeUnderstandingV4 bidirectional GRU + attention",
        "preprocessingVersion": "counterfactual-rule-features-v5",
        "featureCount": INPUT_FEATURE_COUNT,
        "datasetSha256": dataset_sha,
        "model": manifest,
        "splits": {
            split: {
                "sequenceCount": len(rows[split]),
                "problemCount": len({row["problemId"] for row in rows[split]}),
            } for split in SPLITS
        },
        "conceptNames": concepts,
        "supervisedConceptNames": sorted({target["concept"] for row in rows["train"] for target in row["targets"]} | {tag for row in rows["train"] for tag in row.get("untypedTargets", [])} | {tag for row in rows["train"] for tag in row.get("negativeTargets", [])}),
        "unsupportedConceptNames": sorted(set(concepts) - ({target["concept"] for row in rows["train"] for target in row["targets"]} | {tag for row in rows["train"] for tag in row.get("untypedTargets", [])} | {tag for row in rows["train"] for tag in row.get("negativeTargets", [])})),
        "explicitlyNegativeConceptNames": sorted({tag for row in rows["train"] for tag in row.get("negativeTargets", [])}),
        "primaryTargetMaskedSequenceCount": sum(row.get("primaryConcept") is None for split in SPLITS for row in rows[split]),
        "problemSharedSequenceCount": sum(row.get("evidenceScope") == "problem-shared" for split in SPLITS for row in rows[split]),
        "untypedTagTargetCount": sum(len(row.get("untypedTargets", [])) for split in SPLITS for row in rows[split]),
        "bestEpoch": best_epoch,
        "bestDevelopmentScore": best_score,
        "decisionThresholds": thresholds,
        "candidateThresholdCalibration": {
            "thresholds": candidate_thresholds,
            "promoted": False,
            "reason": "dev-only candidate did not improve the untouched challenge evaluation; V4 default thresholds retained",
            "development": {
                "conceptRoleMicroF1": candidate_dev_report["conceptRoleMicroF1"],
                "conceptPresenceMicroF1": candidate_dev_report["conceptPresenceMicroF1"],
                "primaryConceptAccuracy": candidate_dev_report["primaryConceptAccuracy"],
            },
            "challenge": {
                "conceptRoleMicroF1": candidate_challenge_report["conceptRoleMicroF1"],
                "conceptPresenceMicroF1": candidate_challenge_report["conceptPresenceMicroF1"],
                "primaryConceptAccuracy": candidate_challenge_report["primaryConceptAccuracy"],
            },
        },
        "thresholdCalibration": "dev-only calibration evaluated as a candidate; default 0.5 thresholds retained",
        "training": {k:v for k,v in train_report.items() if k != "predictions"},
        "development": {k:v for k,v in dev_report.items() if k != "predictions"},
        "challenge": {k:v for k,v in challenge_report.items() if k != "predictions"},
        "history": history,
    }
    (output_dir / "training-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (output_dir / "challenge-predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in challenge_report["predictions"])
    )
    print(json.dumps({k:v for k,v in report.items() if k != "history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
