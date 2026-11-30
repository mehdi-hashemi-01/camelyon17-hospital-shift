import csv
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

started = perf_counter()
print("[1/4] Loading PyTorch and torchvision...", flush=True)

import torch
from torch.utils.data import DataLoader
from torchvision.models import resnet18

import settings
from settings import BATCH_SIZE, MODEL, ROOT, image_transform

results = ROOT / "results"
metrics_file = results / "validation_metrics.csv"
output = results / "validation_predictions.csv"
with metrics_file.open(encoding="utf-8") as file:
    reference = {row["split"]: row for row in csv.DictReader(file)}

device = "cuda" if torch.cuda.is_available() else "cpu"
print("[2/4] Loading checkpoint:", MODEL, flush=True)
print("Device:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU", flush=True)
model = resnet18(weights=None, num_classes=2).to(device)
model.load_state_dict(torch.load(MODEL, map_location=device, weights_only=True))
model.eval()

print("[3/4] Reading Camelyon17 metadata...", flush=True)
if hasattr(settings, "load_camelyon17"):
    data = settings.load_camelyon17()
else:
    from wilds import get_dataset

    data = get_dataset(dataset="camelyon17", root_dir=str(settings.DATA), download=False)

hospital_col = data.metadata_fields.index("hospital")
print("[4/4] Exporting predictions and checking stage 04 metrics...", flush=True)
# Publish the CSV only after both splits pass the checks.
temp = NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=results, delete=False)
temp_path = Path(temp.name)
try:
    with temp, torch.inference_mode():
        writer = csv.writer(temp)
        writer.writerow(["split", "dataset_index", "hospital", "y_true", "y_pred",
                         "prob_class_1", "confidence", "is_correct"])

        for split in ("id_val", "val"):
            subset = data.get_subset(split, transform=image_transform())
            loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False)
            n = len(subset)
            expected = reference[split]
            if n == 0 or n != int(expected["patches"]):
                raise ValueError(f"{split}: {n} patches, stage 04 reported {expected['patches']}.")

            processed = correct = 0
            split_start = last_log = perf_counter()
            print(f"[{split}] {n:,} patches | reading first batch...", flush=True)
            for batch, (images, labels, metadata) in enumerate(loader, start=1):
                probs = model(images.to(device)).softmax(dim=1).cpu()
                confidence, predictions = probs.max(dim=1)
                matches = predictions == labels
                # Sequential loading keeps batch rows aligned with the original dataset indices.
                indices = subset.indices[processed:processed + len(labels)]
                for i, index in enumerate(indices):
                    writer.writerow([split, int(index), int(metadata[i, hospital_col]),
                                     int(labels[i]), int(predictions[i]), float(probs[i, 1]),
                                     float(confidence[i]), int(matches[i])])

                correct += int(matches.sum())
                processed += len(labels)
                now = perf_counter()
                if batch == 1 or batch == len(loader) or now - last_log >= 15:
                    speed = processed / (now - split_start)
                    eta = timedelta(seconds=round((n - processed) / speed))
                    print(f"[{split}] Batch {batch:,}/{len(loader):,} | {processed:,}/{n:,} "
                          f"({processed / n:.1%}) | {speed:.1f} patches/s | ETA {eta}", flush=True)
                    last_log = now

            expected_correct = round(float(expected["accuracy"]) * n)
            if processed != n or correct != expected_correct:
                raise ValueError(f"{split}: exported {correct}/{processed} correct, "
                                 f"stage 04 reported {expected_correct}/{n}. Check the checkpoint.")
            print(f"[{split}] Stage 04 check passed | accuracy={correct / n:.4f}", flush=True)

    temp_path.replace(output)
finally:
    temp_path.unlink(missing_ok=True)

print(f"Saved {output} | total time {timedelta(seconds=int(perf_counter() - started))}", flush=True)
