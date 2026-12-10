"""Gate auxiliary image inference and export one complete trace per input row."""

import json
from collections import defaultdict
from pathlib import Path

from .config import write_json
from .data import image_paths
from .fusion import Prediction, arbitrate, needs_auxiliary
from .metrics import summarize


def evaluate(config, rows, split, checkpoint_dir, output_dir, device, backend=None):
    selected = [r for r in rows if r["split"] == split]
    if not selected:
        raise ValueError(f"No manifest rows in split {split}")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new output directory: {output}")
    if backend is None:
        from .models import ImageExperts
        backend = ImageExperts(config, checkpoint_dir, device)
    experts = backend
    experts.load("pathology")
    patient_mean = config.get("auxiliary_aggregation") == "patient_mean"
    collect_all = split == "val" and not patient_mean
    modalities = ("ct", "gastro")
    patient_images = defaultdict(dict)
    patient_predictions = {}
    if patient_mean:
        for row in selected:
            for modality in modalities:
                patient_images[row["patient_id"], modality].update(dict.fromkeys(image_paths(row, modality)))
    elif any(len(image_paths(row, modality)) > 1 for row in selected for modality in modalities):
        raise ValueError("Auxiliary image arrays require the patient_mean configuration")
    records = []
    for row in selected:
        pathology = experts.predict("pathology", row["pathology"])
        auxiliary = dict.fromkeys(modalities)
        # Validation exports all available expert outputs so policies can be tuned
        # without re-running image models in the reference configuration.
        if collect_all or needs_auxiliary(pathology, config["policy"]):
            for modality in modalities:
                if patient_mean:
                    key = (row["patient_id"], modality)
                    if key not in patient_predictions:
                        patient_predictions[key] = average_predictions(experts, modality, patient_images[key])
                    auxiliary[modality] = patient_predictions[key]
                else:
                    auxiliary[modality] = experts.predict(modality, next(iter(image_paths(row, modality)), None))
        decision = arbitrate(pathology, auxiliary["ct"], auxiliary["gastro"], config["policy"])
        records.append({"sample_id": row["sample_id"], "patient_id": row["patient_id"],
                        "split": split, "label": row["label"], **decision,
                        "auxiliary_collection": "all_available" if collect_all else "gated",
                        "experts": {name: pred.to_dict() if pred is not None else None
                                    for name, pred in {"pathology": pathology, **auxiliary}.items()}})
        if patient_mean:
            records[-1]["auxiliary_image_counts"] = {
                name: len(patient_images[row["patient_id"], name]) if pred is not None else 0
                for name, pred in auxiliary.items()
            }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
    summary = summarize(records)
    summary["split"] = split
    summary["auxiliary_call_mode"] = "all_available_for_validation" if collect_all else "entropy_gated"
    write_json(output / "metrics.json", summary)
    write_json(output / "config.json", config)
    return summary


def average_predictions(experts, modality, paths):
    if not paths:
        return None
    import numpy as np

    probabilities = [experts.predict(modality, path).probabilities for path in paths]
    mean = np.asarray(probabilities, dtype=np.float32).mean(axis=0)
    return Prediction(tuple(mean))
