"""Station 2: Teacher-Logits für das Training vorberechnen.

Der Teacher (ViT-B/16 mit LoRA, Rang 4) wird eingefroren und einmal über alle
12.768 Trainingsbilder ausgeführt. Gespeichert werden die rohen Logits ohne
Temperatur am CSV-Index, zusammen mit Pfaden, Labels und Bild-Prüfsummen.
"""
import sys
import csv
import hashlib
import time
from pathlib import Path

import torch
import torch_directml
from torch.utils.data import DataLoader, Dataset


# Projektpfade

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT_DIR / "src"))

from vit_lora import load_lora_checkpoint
from pet_dataset import PetDataset, CLASS_NAMES, CLASS_TO_IDX
from train_vit_lora import fingerprint
from evaluate_station1_oxford_test import state_sha


CHECKPOINT_PATH = (
    ROOT_DIR
    / "results"
    / "20261106T110038Z_15000"
    / "seed_42"
    / "vit_b16_lora_r4"
    / "best_lora.pt"
)

TRAIN_CSV = (
    ROOT_DIR
    / "data"
    / "dataset_expansion"
    / "augmented_versions"
    / "20261106T110038Z_15000"
    / "train.csv"
)

BASE_WEIGHTS = (
    Path(torch.hub.get_dir())
    / "checkpoints"
    / "vit_b_16-c867db91.pth"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "station2"
    / "results"
    / "teacher_logits"
)

BATCH_SIZE = 32
EXPECTED_IMAGES = 12768
EXPECTED_CLASSES = 10
EXPECTED_PARAMETERS = 85_953_802


# Referenz-Prüfsummen des Teachers

EXPECTED_CHECKPOINT_SHA = (
    "d5455044f8299a6d5f2110e0ba719c6c47848b5e510ca67a93d88c3573f2b557"
)

EXPECTED_BASE_SHA = (
    "c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9"
)

EXPECTED_TRAIN_SHA = (
    "48db896241f03243b1a3b73339d71cf5ed91d302d95527d9bfe48024993de08c"
)

EXPECTED_FINGERPRINT = (
    "e5967821a6a1a01f5ac869a0ce1219a16810b94d70179186e19a820b240c0444"
)

EXPECTED_STATE_SHA = (
    "3db7d41a20297f1b1eadd1c2410b1ea90fcc3025a110fc8fa38372a948e699b8"
)


# Prüfsummen

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def verify_file(path, expected_hash):

    if not path.is_file():
        raise FileNotFoundError(path)

    actual_hash = sha256_file(path)

    if actual_hash != expected_hash:
        raise RuntimeError(
            f"Prüfsumme stimmt nicht: {path}"
        )

    print(f"SHA-256 OK: {path.name}")

    return actual_hash


# Datensatz, der zusätzlich den CSV-Index liefert

class IndexedPetDataset(Dataset):

    """PetDataset, das zusätzlich den CSV-Index jedes Bildes liefert."""
    def __init__(self, dataset):

        self.dataset = dataset

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, index):

        image, label = self.dataset[index]

        return image, label, index


# Hauptprogramm

def main():

    """Berechnet die Teacher-Logits einmalig und speichert sie mit Prüfsummen."""
    start_time = time.perf_counter()

    print("=" * 60)
    print("Station 2 - Teacher-Logits berechnen")
    print("=" * 60)

    # Sicherstellen, dass relative Bildpfade funktionieren
    if Path.cwd().resolve() != ROOT_DIR:

        raise RuntimeError(
            "Bitte das Skript im Projekt-Hauptordner starten."
        )

    # Vorhandene Ergebnisse nicht überschreiben
    if OUTPUT_DIR.exists():

        raise FileExistsError(
            f"Ausgabeordner existiert bereits: {OUTPUT_DIR}"
        )

    # Eingabedateien prüfen

    print("\nDateien werden überprüft...")

    checkpoint_sha = verify_file(
        CHECKPOINT_PATH,
        EXPECTED_CHECKPOINT_SHA
    )

    base_sha = verify_file(
        BASE_WEIGHTS,
        EXPECTED_BASE_SHA
    )

    train_sha = verify_file(
        TRAIN_CSV,
        EXPECTED_TRAIN_SHA
    )

    # Teacher laden (LoRA-α wird aus dem Checkpoint gelesen)

    print("\nTeacher wird geladen...")

    teacher, preprocess, config, checkpoint = (
        load_lora_checkpoint(CHECKPOINT_PATH)
    )

    if config["rank"] != 4:
        raise RuntimeError("Falscher LoRA-Rank")

    if config["alpha"] != 16:
        raise RuntimeError("Falsches LoRA-Alpha")

    if config["scaling"] != 4.0:
        raise RuntimeError("Falsche LoRA-Skalierung")

    if checkpoint["epoch"] != 1:
        raise RuntimeError("Falsche Teacher-Epoche")

    if config["classes"] != CLASS_NAMES:
        raise RuntimeError("Falsche Klassenreihenfolge")

    total_parameters = sum(
        p.numel() for p in teacher.parameters()
    )

    if total_parameters != EXPECTED_PARAMETERS:
        raise RuntimeError("Falsche Parameterzahl")

    # Fingerabdruck vor dem Einfrieren prüfen; danach zählen auch LoRA und Kopf als eingefroren
    if fingerprint(teacher) != EXPECTED_FINGERPRINT:

        raise RuntimeError(
            "Backbone-Fingerprint stimmt nicht"
        )

    state_before = state_sha(teacher)

    if state_before != EXPECTED_STATE_SHA:

        raise RuntimeError(
            "Teacher-Modellzustand stimmt nicht"
        )

    print("Teacher-Prüfungen bestanden")

    # Teacher einfrieren: keine Gradienten, Dropout aus

    teacher.requires_grad_(False)
    teacher.eval()

    if any(p.requires_grad for p in teacher.parameters()):

        raise RuntimeError(
            "Teacher nicht vollständig eingefroren"
        )

    if any(module.training for module in teacher.modules()):

        raise RuntimeError("Eval-Modus nicht vollständig aktiv")

    print("Teacher vollständig eingefroren")

    device = torch_directml.device()

    teacher = teacher.to(device)

    print("Verwendetes Gerät:", device)

    # Trainingsbilder in CSV-Reihenfolge laden

    print("\nTrainingsdatensatz wird geladen...")

    dataset = PetDataset(
        csv_file=TRAIN_CSV,
        transform=preprocess
    )

    if len(dataset) != EXPECTED_IMAGES:

        raise RuntimeError(
            f"Falsche Bildanzahl: {len(dataset)}"
        )

    paths = [
        sample["path"]
        for sample in dataset.samples
    ]

    expected_labels = torch.tensor(
        [
            CLASS_TO_IDX[sample["breed"]]
            for sample in dataset.samples
        ],
        dtype=torch.long
    )

    if len(set(paths)) != EXPECTED_IMAGES:

        raise RuntimeError("Doppelte Bildpfade")

    indexed_dataset = IndexedPetDataset(dataset)

    loader = DataLoader(
        indexed_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )

    print("Trainingsbilder:", len(dataset))
    print("Klassen:", len(CLASS_NAMES))
    print("Batches:", len(loader))

    # Bild-Prüfsummen für die spätere Zuordnungsprüfung

    print("\nBild-Prüfsummen werden berechnet...")

    image_hashes = [
        sha256_file(Path(path))
        for path in paths
    ]


    all_logits = torch.empty(
        (EXPECTED_IMAGES, EXPECTED_CLASSES),
        dtype=torch.float32
    )

    seen = torch.zeros(
        EXPECTED_IMAGES,
        dtype=torch.bool
    )

    processed_images = 0

    # Rohe Logits ohne Temperatur; T wird erst im Verlust angewendet

    print("\nTeacher-Logits werden berechnet...")

    inference_start = time.perf_counter()

    with torch.no_grad():

        for batch_number, (images, labels, indices) in enumerate(
            loader, start=1
        ):

            images = images.to(device)

            logits = teacher(images).cpu()

            if logits.shape != (
                len(indices), EXPECTED_CLASSES
            ):

                raise RuntimeError("Falsche Logit-Form")

            if logits.dtype != torch.float32:

                raise RuntimeError("Falscher Datentyp")

            if not torch.isfinite(logits).all():

                raise RuntimeError("Ungültige Logits")

            if not torch.equal(
                labels, expected_labels[indices]
            ):

                raise RuntimeError("Falsche Label-Zuordnung")

            if indices.unique().numel() != indices.numel():

                raise RuntimeError("Doppelte Indizes im Batch")

            if seen[indices].any():

                raise RuntimeError("Index mehrfach verarbeitet")

            # Logits an ihrem ursprünglichen CSV-Index speichern
            all_logits[indices] = logits

            seen[indices] = True

            processed_images += len(indices)

            if batch_number % 10 == 0 or batch_number == len(loader):

                progress = (
                    processed_images
                    / EXPECTED_IMAGES
                    * 100
                )

                print(
                    f"Batch {batch_number}/{len(loader)} | "
                    f"{processed_images}/{EXPECTED_IMAGES} Bilder | "
                    f"{progress:.1f} %"
                )

    inference_time = time.perf_counter() - inference_start

    # Ergebnis prüfen

    if not seen.all():

        raise RuntimeError("Nicht alle Bilder verarbeitet")

    if processed_images != EXPECTED_IMAGES:

        raise RuntimeError("Unvollständiger Logit-Cache")

    if not torch.isfinite(all_logits).all():

        raise RuntimeError("Logit-Cache enthält ungültige Werte")

    teacher = teacher.cpu()

    if state_sha(teacher) != state_before:

        raise RuntimeError(
            "Teacher-Gewichte wurden verändert"
        )

    verify_file(CHECKPOINT_PATH, checkpoint_sha)
    verify_file(BASE_WEIGHTS, base_sha)
    verify_file(TRAIN_CSV, train_sha)

    # Prüfen, ob Bilddateien unverändert geblieben sind
    for path, expected_hash in zip(paths, image_hashes):

        if sha256_file(Path(path)) != expected_hash:

            raise RuntimeError(
                f"Bilddatei wurde verändert: {path}"
            )

    # Cache mit Metadaten zusammenstellen

    cache = {
        "dataset": "20261106T110038Z_15000",
        "logits": all_logits,
        "labels": expected_labels,
        "paths": paths,
        "image_sha256": image_hashes,
        "class_names": list(CLASS_NAMES),
        "train_sha256": train_sha,
        "teacher_checkpoint_sha256": checkpoint_sha,
        "teacher_base_sha256": base_sha,
        "teacher_state_sha256": state_before,
        "teacher_model": "ViT-B/16",
        "lora_rank": 4,
        "lora_alpha": 16,
        "teacher_epoch": 1,
        "preprocessing": repr(preprocess)
    }

    # Erst in einen temporären Ordner schreiben, damit kein halber Cache entsteht
    temp_dir = OUTPUT_DIR.with_name("teacher_logits_tmp")

    temp_dir.mkdir(parents=True, exist_ok=False)

    cache_path = temp_dir / "train_logits.pt"

    torch.save(cache, cache_path)

    # Gespeicherten Cache erneut laden und prüfen
    restored = torch.load(
        cache_path,
        map_location="cpu",
        weights_only=True
    )

    if not torch.equal(restored["logits"], all_logits):

        raise RuntimeError("Gespeicherte Logits stimmen nicht")

    if not torch.equal(restored["labels"], expected_labels):

        raise RuntimeError("Gespeicherte Labels stimmen nicht")

    for key in cache:

        if key not in ("logits", "labels"):

            if restored[key] != cache[key]:

                raise RuntimeError(
                    f"Cache-Metadaten stimmen nicht: {key}"
                )

    print("\nPT-Cache erfolgreich geprüft")

    # Lesbare CSV-Fassung

    csv_path = temp_dir / "train_logits.csv"

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "index",
                "path",
                "label",
                "breed",
                "sha256"
            ]
            + [
                f"logit_{i}"
                for i in range(EXPECTED_CLASSES)
            ]
        )

        for index in range(EXPECTED_IMAGES):

            label = expected_labels[index].item()

            writer.writerow(
                [
                    index,
                    paths[index],
                    label,
                    CLASS_NAMES[label],
                    image_hashes[index]
                ]
                + all_logits[index].tolist()
            )


    cache_sha = sha256_file(cache_path)

    (temp_dir / "train_logits.sha256").write_text(
        f"{cache_sha}  train_logits.pt\n",
        encoding="utf-8"
    )


    elapsed = time.perf_counter() - start_time

    throughput = EXPECTED_IMAGES / inference_time

    summary = (
        "Station 2 - Teacher-Logit-Cache\n"
        "Status: ALLE PRÜFUNGEN BESTANDEN\n"
        f"Bilder: {processed_images}\n"
        f"Logit-Form: {list(all_logits.shape)}\n"
        f"Logits insgesamt: {all_logits.numel()}\n"
        f"Berechnungsdauer: {inference_time:.2f} Sekunden\n"
        f"Gesamtdauer: {elapsed:.2f} Sekunden\n"
        f"Durchsatz: {throughput:.2f} Bilder/s\n"
        f"Cache-SHA256: {cache_sha}\n"
        "Teacher-Gewichte unverändert: JA\n"
        "Oxford-Testbilder verwendet: NEIN\n"
    )

    (temp_dir / "precompute.log").write_text(
        summary,
        encoding="utf-8"
    )

    # Nur vollständig geschriebenen Cache freigeben
    temp_dir.rename(OUTPUT_DIR)


    print("\n" + "=" * 60)
    print("ABSCHLUSS")
    print("=" * 60)

    print(summary)
    print("Ergebnisse gespeichert unter:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()