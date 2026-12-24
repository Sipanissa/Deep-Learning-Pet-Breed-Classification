"""Station 2: Training des DeiT-Tiny-Students (E1 bis E6, Pilot- und Hauptphase).

Alle Experimente eines Seeds starten mit denselben Gewichten und sehen dieselbe
Datenreihenfolge; sie unterscheiden sich nur im Verlust. Lernraten, Ereignisse und
Quellcode-Prüfsummen werden protokolliert; ein Abbruch lässt sich exakt fortsetzen.
"""
import os

os.environ["TIMM_FUSED_ATTN"] = "0"

import sys
import argparse
import csv
import io
import hashlib
import json
import math
import random
import time
import platform
import subprocess
import importlib.metadata

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_directml

from torch.utils.data import DataLoader

from dataset_kd import (
    KDPetDataset,
    build_validation_dataset,
    sha256_file,
    verify_sha256,
    TRAIN_CSV,
    VAL_CSV,
    CACHE_PATH,
    CLASS_NAMES
)

from student_deit import build_student
from kd_loss import KnowledgeDistillationLoss


# Pfade und feste Einstellungen

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src"))

from vit_lora import AdamWNoLerp

RESULTS_DIR = ROOT / "station2" / "results"
INIT_DIR = RESULTS_DIR / "init"

EXPECTED_VAL_SHA256 = (
    "4f4a266f61fc7319d521c244957734dcb6c7726d5f6a1c2cc6817831e8ce6819"
)

TEACHER_PATH = (
    ROOT
    / "results"
    / "20261106T110038Z_15000"
    / "seed_42"
    / "vit_b16_lora_r4"
    / "best_lora.pt"
)

TEACHER_BASE_PATH = (
    Path(torch.hub.get_dir())
    / "checkpoints"
    / "vit_b_16-c867db91.pth"
)

DEIT_WEIGHTS_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--timm--deit_tiny_patch16_224.fb_in1k"
    / "snapshots"
    / "80e968688553f219e4a86f940ed945a23709c16f"
    / "model.safetensors"
)

EXPECTED_DEIT_SHA256 = (
    "21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e"
)

EXPERIMENTS = {
    "E1": (0.00, 4.0),
    "E2": (0.25, 4.0),
    "E3": (0.50, 4.0),
    "E4": (0.75, 4.0),
    "E5": (0.50, 2.0),
    "E6": (0.50, 8.0)
}

SEEDS = [42, 123, 2026]

PILOT_EPOCHS = 3
MAIN_EPOCHS = 20

BATCH_SIZE = 32
BACKBONE_LR = 1e-4
HEAD_LR = 1e-3
MIN_LR = 1e-6

WEIGHT_DECAY = 0.05
WARMUP_EPOCHS = 1

NUM_CLASSES = 10
EXPECTED_PARAMETERS = 5526346


# Zufallszustände für exaktes Fortsetzen

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_rng_state():

    np_state = np.random.get_state()

    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "numpy": (
            np_state[0],
            np_state[1].tolist(),
            np_state[2],
            np_state[3],
            np_state[4]
        )
    }


def restore_rng_state(state):

    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])

    np_state = state["numpy"]

    np.random.set_state((
        np_state[0],
        np.array(np_state[1], dtype=np.uint32),
        np_state[2],
        np_state[3],
        np_state[4]
    ))


# Atomares Speichern über .tmp-Dateien

def cpu_copy(value):

    if isinstance(value, torch.Tensor):

        return value.detach().cpu().clone()

    if isinstance(value, dict):

        return {
            key: cpu_copy(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            cpu_copy(item)
            for item in value
        ]

    if isinstance(value, tuple):

        return tuple(
            cpu_copy(item)
            for item in value
        )

    return value


def save_checkpoint(path, checkpoint):

    """Schreibt atomar: erst .tmp, dann umbenennen."""
    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        cpu_copy(checkpoint),
        temporary_path
    )

    temporary_path.replace(path)


def save_text(path, text):

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="\n"
    ) as file:

        file.write(text)

    temporary_path.replace(path)


def save_json(path, data):

    save_text(
        path,
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        )
    )


# Zeitstempel und Ereignisprotokoll

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def add_event(
    run_dir,
    event_name,
    epoch,
    global_step,
    **extra
):

    path = run_dir / "events.json"

    if path.exists():

        events = json.loads(
            path.read_text(encoding="utf-8")
        )

    else:

        events = []

    events.append({
        "event": event_name,
        "timestamp_utc": utc_now(),
        "epoch": epoch,
        "global_step": global_step,
        **extra
    })

    save_json(path, events)


# Provenienz: Versionen, Gerät, Quellcode-Prüfsummen

def git_command(*arguments):

    result = subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True
    )

    return result.stdout.strip()


def get_cpu_name():

    if platform.system() == "Windows":

        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:

            name, _ = winreg.QueryValueEx(
                key,
                "ProcessorNameString"
            )

        return name.strip()

    return platform.processor()


def get_provenance():

    source_files = [
        "station2/src/train_student.py",
        "station2/src/student_deit.py",
        "station2/src/dataset_kd.py",
        "station2/src/kd_loss.py",
        "station2/src/precompute_teacher_logits.py",
        "src/vit_lora.py",
        "src/pet_dataset.py"
    ]

    return {
        "timestamp_utc": utc_now(),

        "python": platform.python_version(),

        "packages": {
            name: importlib.metadata.version(name)

            for name in [
                "torch",
                "torchvision",
                "timm",
                "torch-directml",
                "safetensors",
                "numpy"
            ]
        },

        "cpu": get_cpu_name(),

        "gpu": torch_directml.device_name(0),

        "os": platform.platform(),

        "git_commit": git_command(
            "rev-parse", "HEAD"
        ),

        "git_dirty": bool(
            git_command("status", "--porcelain")
        ),

        "source_sha256": {
            name: sha256_file(ROOT / name)

            for name in source_files
        }
    }


def verify_provenance(old, new):

    """Fortsetzen nur bei unveränderten Versionen, Geräten und Quellcode-Prüfsummen."""
    required_equal = [
        "python",
        "packages",
        "cpu",
        "gpu",
        "source_sha256"
    ]

    for key in required_equal:

        if old[key] != new[key]:

            raise RuntimeError(
                f"Resume nicht möglich: {key} verändert"
            )


# Gewichtsdateien prüfen

def verify_model_files(cache):

    teacher_sha = cache[
        "teacher_checkpoint_sha256"
    ]

    base_sha = cache[
        "teacher_base_sha256"
    ]

    verify_sha256(
        TEACHER_PATH,
        teacher_sha
    )

    verify_sha256(
        TEACHER_BASE_PATH,
        base_sha
    )

    verify_sha256(
        DEIT_WEIGHTS_PATH,
        EXPECTED_DEIT_SHA256
    )

    return {
        "teacher_checkpoint_sha256": teacher_sha,
        "teacher_base_sha256": base_sha,
        "deit_weights_sha256": EXPECTED_DEIT_SHA256
    }


# Student laden

def load_student(seed):

    init_path = (
        INIT_DIR / f"student_init_seed{seed}.pt"
    )

    sha_path = init_path.with_suffix(
        ".sha256"
    )

    expected_sha = (
        sha_path
        .read_text(encoding="utf-8")
        .strip()
        .split()[0]
    )

    verify_sha256(
        init_path,
        expected_sha
    )

    checkpoint = torch.load(
        init_path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["seed"] != seed:

        raise RuntimeError("Falscher Seed")

    if checkpoint["class_names"] != CLASS_NAMES:

        raise RuntimeError(
            "Falsche Klassenreihenfolge"
        )

    model = build_student(
        pretrained=False,
        optimized=True
    )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    if (
        parameters != EXPECTED_PARAMETERS
        or trainable != EXPECTED_PARAMETERS
    ):

        raise RuntimeError(
            "Parameteranzahl stimmt nicht"
        )

    print("Student erfolgreich geladen")
    print("Parameter:", parameters)
    print("Trainierbare Parameter:", trainable)

    return model, expected_sha


# Optimizer

def build_optimizer(model):

    """AdamW ohne lerp (DirectML) mit vier Gruppen: Backbone und Kopf, jeweils mit und ohne Weight Decay."""
    backbone_decay = []
    backbone_no_decay = []

    head_decay = []
    head_no_decay = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:

            continue

        is_head = name.startswith("head.")

        no_decay = (
            parameter.ndim == 1
            or name.endswith(".bias")
            or name in (
                "pos_embed",
                "cls_token"
            )
        )

        if is_head:

            if no_decay:
                head_no_decay.append(parameter)
            else:
                head_decay.append(parameter)

        else:

            if no_decay:
                backbone_no_decay.append(parameter)
            else:
                backbone_decay.append(parameter)

    groups = [
        {
            "params": backbone_decay,
            "lr": BACKBONE_LR,
            "base_lr": BACKBONE_LR,
            "weight_decay": WEIGHT_DECAY
        },
        {
            "params": backbone_no_decay,
            "lr": BACKBONE_LR,
            "base_lr": BACKBONE_LR,
            "weight_decay": 0.0
        },
        {
            "params": head_decay,
            "lr": HEAD_LR,
            "base_lr": HEAD_LR,
            "weight_decay": WEIGHT_DECAY
        },
        {
            "params": head_no_decay,
            "lr": HEAD_LR,
            "base_lr": HEAD_LR,
            "weight_decay": 0.0
        }
    ]

    return AdamWNoLerp(
        groups,
        betas=(0.9, 0.999),
        eps=1e-8
    )


# Lernratenplan

def update_learning_rate(
    optimizer,
    global_step,
    steps_per_epoch,
    epochs,
    phase
):

    """Lernrate je Optimizer-Schritt.

    Hauptläufe: lineares Aufwärmen von 1 % auf 100 % (Schritt 0 bis 398),
    danach Kosinus-Abfall auf exakt 1e-6 im letzten Schritt.
    Der Plan hängt nur vom globalen Schritt ab und ist nach dem Fortsetzen automatisch richtig.
    """
    warmup_steps = (
        WARMUP_EPOCHS * steps_per_epoch
    )

    total_steps = epochs * steps_per_epoch

    for group in optimizer.param_groups:

        base_lr = group["base_lr"]

        if global_step < warmup_steps:

            if phase == "pilot":

                # Pilot: ursprüngliche Formel, bleibt für die Reproduzierbarkeit der Pilotläufe
                lr = base_lr * (
                    (global_step + 1)
                    / warmup_steps
                )

            else:

                # Hauptläufe: lineares Aufwärmen von 1 % auf 100 % bis Schritt 398
                lr = base_lr * (
                    0.01
                    + 0.99 * global_step
                    / (warmup_steps - 1)
                )

        else:

            progress = (
                global_step - warmup_steps + 1
            ) / (
                total_steps - warmup_steps
            )

            progress = min(progress, 1.0)

            lr = MIN_LR + (
                base_lr - MIN_LR
            ) * 0.5 * (
                1 + math.cos(math.pi * progress)
            )

        group["lr"] = lr

    return [
        float(group["lr"])

        for group in optimizer.param_groups
    ]


# Identische Datenreihenfolge je Seed

def build_train_loader(
    dataset,
    seed,
    epoch,
    workers
):

    """Reihenfolge nur aus Seed und Epoche (seed + 10000 · epoch).

    Damit sehen E1 bis E6 eines Seeds dieselbe Reihenfolge; ihre SHA-256 wird protokolliert.
    """
    order_generator = torch.Generator()

    order_generator.manual_seed(
        seed + epoch * 10000
    )

    order = torch.randperm(
        len(dataset),
        generator=order_generator
    ).tolist()

    order_sha256 = hashlib.sha256(
        json.dumps(
            order,
            separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()

    loader_generator = torch.Generator()

    loader_generator.manual_seed(
        seed + epoch * 10000 + 1
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=order,
        num_workers=workers,
        generator=loader_generator,
        drop_last=False
    )

    return loader, order, order_sha256


# Training einer Epoche

def train_one_epoch(
    model,
    loader,
    expected_order,
    criterion,
    optimizer,
    device,
    global_step,
    epoch,
    epochs,
    phase
):

    """Eine Trainingsepoche; prüft zusätzlich die tatsächlich gesehene Datenreihenfolge."""
    model.train()

    total_loss_sum = 0.0
    ce_loss_sum = 0.0
    kd_loss_sum = 0.0

    correct = 0
    samples = 0

    seen_indices = []
    lr_records = []

    start = time.perf_counter()

    for batch_number, batch in enumerate(
        loader,
        start=1
    ):

        images, labels, teacher_logits, indices = batch

        seen_indices.extend(
            indices.tolist()
        )

        images = images.to(device)
        labels = labels.to(device)

        if criterion.kd_alpha > 0:

            teacher_logits = teacher_logits.to(
                device
            )

        else:

            teacher_logits = None

        learning_rates = update_learning_rate(
            optimizer,
            global_step,
            len(loader),
            epochs,
            phase
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        student_logits = model(images)

        total_loss, ce_loss, kd_loss = criterion(
            student_logits,
            labels,
            teacher_logits
        )

        loss_value = total_loss.item()

        if not math.isfinite(loss_value):

            raise RuntimeError(
                "Ungültiger Trainingsverlust"
            )

        total_loss.backward()

        optimizer.step()

        if phase == "main":

            lr_records.append({
                "global_step": global_step,
                "epoch": epoch,
                "batch": batch_number,
                "backbone_decay": learning_rates[0],
                "backbone_no_decay": learning_rates[1],
                "head_decay": learning_rates[2],
                "head_no_decay": learning_rates[3]
            })

        global_step += 1

        batch_size = labels.size(0)

        total_loss_sum += (
            loss_value * batch_size
        )

        ce_loss_sum += (
            ce_loss.item() * batch_size
        )

        kd_loss_sum += (
            kd_loss.item() * batch_size
        )

        predictions = (
            student_logits.detach().argmax(dim=1)
        )

        correct += (
            predictions == labels
        ).sum().item()

        samples += batch_size

        if (
            batch_number % 50 == 0
            or batch_number == len(loader)
        ):

            elapsed = time.perf_counter() - start

            print(
                f"Epoche {epoch}/{epochs} | "
                f"Batch {batch_number}/{len(loader)} | "
                f"Loss: {total_loss_sum / samples:.4f} | "
                f"Accuracy: {100 * correct / samples:.2f}% | "
                f"{samples / elapsed:.2f} Bilder/s"
            )

    if seen_indices != expected_order:

        raise RuntimeError(
            "Datenreihenfolge stimmt nicht"
        )

    duration = time.perf_counter() - start

    metrics = {
        "train_loss": total_loss_sum / samples,
        "train_ce_loss": ce_loss_sum / samples,
        "train_kd_loss": kd_loss_sum / samples,
        "train_accuracy": correct / samples,
        "train_seconds": duration,
        "images_per_second": samples / duration,
        "global_step": global_step
    }

    if phase == "main":

        metrics["lr_records"] = lr_records

    return metrics


# Validierung

@torch.no_grad()
def validate(model, loader, device, phase):

    """Auswertung auf der Validierung; Auswahlkriterium ist die Macro-F1."""
    model.eval()

    total_loss = 0.0
    total = 0
    correct = 0

    confusion_matrix = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.long
    )

    all_predictions = []

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)

        loss = F.cross_entropy(
            logits,
            labels
        )

        if not math.isfinite(loss.item()):

            raise RuntimeError(
                "Ungültiger Validierungsverlust"
            )

        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

        labels_cpu = labels.cpu()
        predictions_cpu = predictions.cpu()

        all_predictions.extend(
            predictions_cpu.tolist()
        )

        indices = (
            labels_cpu * NUM_CLASSES
            + predictions_cpu
        )

        confusion_matrix += torch.bincount(
            indices,
            minlength=NUM_CLASSES ** 2
        ).reshape(
            NUM_CLASSES,
            NUM_CLASSES
        )

    if phase == "pilot":

        matrix = confusion_matrix.float()

    else:

        matrix = confusion_matrix.double()

    tp = matrix.diag()

    fp = matrix.sum(dim=0) - tp
    fn = matrix.sum(dim=1) - tp

    denominator = 2 * tp + fp + fn

    f1 = torch.where(
        denominator > 0,
        2 * tp / denominator.clamp(min=1),
        torch.zeros_like(tp)
    )

    return {
        "val_loss": total_loss / total,
        "val_accuracy": correct / total,
        "val_macro_f1": f1.mean().item(),
        "val_f1_per_class": f1.tolist(),
        "confusion_matrix": confusion_matrix.tolist(),
        "predictions": all_predictions
    }


# Kontrolle der Optimizer-Schritte

def verify_optimizer_steps(
    model,
    optimizer,
    global_step
):

    for parameter in model.parameters():

        if not parameter.requires_grad:

            continue

        if parameter not in optimizer.state:

            raise RuntimeError(
                "Optimizer-Zustand fehlt"
            )

        step = optimizer.state[
            parameter
        ]["step"]

        if int(step) != global_step:

            raise RuntimeError(
                "Optimizer-Schrittzähler falsch"
            )


# CSV-Protokolle

def create_csv_text(rows, fields):

    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        fieldnames=fields,
        extrasaction="ignore",
        lineterminator="\n"
    )

    writer.writeheader()
    writer.writerows(rows)

    return buffer.getvalue()


def save_training_logs(
    run_dir,
    history,
    steps_per_epoch,
    global_step,
    resumed=False
):

    lr_rows = []

    for epoch_record in history:

        lr_rows.extend(
            epoch_record["lr_records"]
        )

    expected_count = (
        len(history) * steps_per_epoch
    )

    if len(lr_rows) != expected_count:

        raise RuntimeError(
            "Falsche Anzahl an LR-Einträgen"
        )

    if len(lr_rows) != global_step:

        raise RuntimeError(
            "LR-Protokoll und Checkpoint inkonsistent"
        )

    actual_steps = [
        row["global_step"]
        for row in lr_rows
    ]

    if actual_steps != list(range(global_step)):

        raise RuntimeError(
            "Fehlende oder doppelte Optimizer-Schritte"
        )

    lr_fields = [
        "global_step",
        "epoch",
        "batch",
        "backbone_decay",
        "backbone_no_decay",
        "head_decay",
        "head_no_decay"
    ]

    lr_text = create_csv_text(
        lr_rows,
        lr_fields
    )

    lr_path = run_dir / "lr_schedule.csv"

    rebuild_needed = (
        not lr_path.exists()
        or lr_path.read_text(
            encoding="utf-8"
        ) != lr_text
    )

    save_text(
        lr_path,
        lr_text
    )

    if resumed and rebuild_needed:

        add_event(
            run_dir,
            "lr_log_rebuilt",
            len(history),
            global_step
        )

    training_fields = [
        "epoch",
        "train_loss",
        "train_ce_loss",
        "train_kd_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "val_macro_f1",
        "train_seconds",
        "val_seconds",
        "images_per_second",
        "global_step",
        "order_sha256"
    ]

    training_text = create_csv_text(
        history,
        training_fields
    )

    save_text(
        run_dir / "training_log.csv",
        training_text
    )


# Durchsatz der DataLoader-Worker messen

def benchmark_workers(dataset, seed):

    results = {}

    for workers in [0, 2, 4]:

        loader, _, _ = build_train_loader(
            dataset,
            seed,
            epoch=1,
            workers=workers
        )

        start = time.perf_counter()
        samples = 0

        for batch_number, batch in enumerate(
            loader,
            start=1
        ):

            samples += batch[0].size(0)

            if batch_number >= 100:

                break

        duration = time.perf_counter() - start

        results[workers] = samples / duration

        print(
            f"Workers: {workers} | "
            f"{samples / duration:.2f} Bilder/s"
        )

    print(
        "Schnellste Einstellung:",
        max(results, key=results.get)
    )

    print("Kein Modelltraining durchgeführt")


# Hauptprogramm

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--phase",
        choices=["pilot", "main"],
        default="pilot"
    )

    parser.add_argument(
        "--experiment",
        choices=list(EXPERIMENTS),
        default="E1"
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=42
    )

    parser.add_argument(
        "--workers",
        type=int,
        choices=[0, 2, 4],
        default=0
    )

    parser.add_argument(
        "--run-name",
        default=None
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--stop-after",
        type=int,
        default=None
    )

    parser.add_argument(
        "--benchmark-workers",
        action="store_true"
    )

    args = parser.parse_args()

    phase = args.phase

    epochs = (
        PILOT_EPOCHS
        if phase == "pilot"
        else MAIN_EPOCHS
    )

    if args.stop_after is None:

        args.stop_after = epochs

    if not 1 <= args.stop_after <= epochs:

        parser.error(
            f"--stop-after muss zwischen 1 und {epochs} liegen"
        )

    if phase == "main":

        if args.workers != 0:

            parser.error(
                "Haupttraining erlaubt nur 0 Workers"
            )

        if args.run_name is not None:

            parser.error(
                "--run-name ist nur für Pilotläufe erlaubt"
            )

        if args.benchmark_workers:

            parser.error(
                "Benchmark nur im Pilotmodus"
            )

    else:

        if args.run_name is None:

            args.run_name = "pilot1"

        if not (
            args.run_name
            and all(
                c.isalnum() or c in "-_"
                for c in args.run_name
            )
        ):

            parser.error("Ungültiger Laufname")

    set_seed(args.seed)

    print("=" * 60)
    print("Station 2 - DeiT-Tiny Training")
    print("Phase:", phase)
    print("=" * 60)

    verify_sha256(
        VAL_CSV,
        EXPECTED_VAL_SHA256
    )

    train_dataset = KDPetDataset(
        verify_images=True
    )

    if args.benchmark_workers:

        benchmark_workers(
            train_dataset,
            args.seed
        )

        return

    val_dataset = build_validation_dataset()

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=args.workers
    )

    steps_per_epoch = math.ceil(
        len(train_dataset) / BATCH_SIZE
    )

    if steps_per_epoch != 399:

        raise RuntimeError(
            "Erwartet werden exakt 399 Schritte"
        )

    alpha, temperature = EXPERIMENTS[
        args.experiment
    ]

    device = torch_directml.device()

    print("Gerät:", device)
    print("Experiment:", args.experiment)
    print("Seed:", args.seed)
    print("KD-Alpha:", alpha)
    print("Temperatur:", temperature)
    print("Epochen:", epochs)
    print("Gesamtschritte:", epochs * steps_per_epoch)

    model, init_sha = load_student(
        args.seed
    )

    model = model.to(device)

    optimizer = build_optimizer(model)

    criterion = KnowledgeDistillationLoss(
        kd_alpha=alpha,
        temperature=temperature
    )

    run_dir = (
        RESULTS_DIR
        / phase
        / args.experiment
        / f"seed_{args.seed}"
    )

    if phase == "pilot":

        run_dir = run_dir / args.run_name

    latest_path = run_dir / "latest.pt"
    best_path = run_dir / "best.pt"
    config_path = run_dir / "run_config.json"

    # Originale Pilot-Konfiguration erhalten
    config = {
        "phase": phase,
        "experiment": args.experiment,
        "model": "DeiT-Tiny/16",
        "seed": args.seed,
        "kd_alpha": alpha,
        "temperature": temperature,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "workers": args.workers,
        "backbone_lr": BACKBONE_LR,
        "head_lr": HEAD_LR,
        "min_lr": MIN_LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_epochs": WARMUP_EPOCHS,
        "optimizer": "AdamWNoLerp",
        "train_sha256": sha256_file(TRAIN_CSV),
        "val_sha256": sha256_file(VAL_CSV),
        "cache_sha256": sha256_file(CACHE_PATH),
        "init_sha256": init_sha,
        "class_names": CLASS_NAMES
    }

    provenance = None

    if phase == "main":

        config.update({
            "steps_per_epoch": steps_per_epoch,
            "total_steps": epochs * steps_per_epoch,
            "scheduler": "linear_1_percent_then_cosine",
            "early_stopping": False,
            "selection": "max_val_macro_f1_earliest_tie",
            "f1_dtype": "float64"
        })

        config.update(
            verify_model_files(
                train_dataset.cache
            )
        )

        provenance = get_provenance()

    start_epoch = 1
    global_step = 0

    history = []

    best_f1 = -1.0
    best_epoch = 0
    best_state = None

    committed_epoch = 0
    committed_step = 0

    # Fortsetzen nach Abbruch

    if args.resume:

        if not latest_path.is_file():

            raise FileNotFoundError(latest_path)

        checkpoint = torch.load(
            latest_path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["config"] != config:

            raise RuntimeError(
                "Resume-Konfiguration stimmt nicht"
            )

        if checkpoint["epoch"] >= epochs:

            raise RuntimeError(
                "Dieser Lauf ist bereits abgeschlossen"
            )

        if args.stop_after <= checkpoint["epoch"]:

            raise RuntimeError(
                "--stop-after liegt vor der nächsten Epoche"
            )

        if phase == "main":

            metadata = json.loads(
                config_path.read_text(
                    encoding="utf-8"
                )
            )

            if metadata["config"] != config:

                raise RuntimeError(
                    "run_config.json stimmt nicht"
                )

            verify_provenance(
                metadata["provenance"][0],
                provenance
            )

            metadata["provenance"].append(
                provenance
            )

            save_json(
                config_path,
                metadata
            )

        model.load_state_dict(
            checkpoint["model_state"],
            strict=True
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        start_epoch = checkpoint["epoch"] + 1
        global_step = checkpoint["global_step"]

        committed_epoch = checkpoint["epoch"]
        committed_step = global_step

        best_f1 = checkpoint["best_f1"]
        best_epoch = checkpoint["best_epoch"]
        best_state = checkpoint["best_state"]

        history = checkpoint["history"]

        verify_optimizer_steps(
            model,
            optimizer,
            global_step
        )

        restore_rng_state(
            checkpoint["rng_state"]
        )

        save_checkpoint(
            best_path,
            {
                "state_dict": best_state,
                "epoch": best_epoch,
                "val_macro_f1": best_f1,
                "config": config
            }
        )

        save_json(
            run_dir / "history.json",
            history
        )

        if phase == "main":

            events_path = run_dir / "events.json"

            if events_path.exists():

                events = json.loads(
                    events_path.read_text(
                        encoding="utf-8"
                    )
                )

            else:

                events = []

            if not events or events[-1]["event"] not in (
                "paused",
                "aborted"
            ):

                add_event(
                    run_dir,
                    "interruption_detected",
                    committed_epoch,
                    committed_step
                )

            save_training_logs(
                run_dir,
                history,
                steps_per_epoch,
                global_step,
                resumed=True
            )

            add_event(
                run_dir,
                "resume",
                start_epoch,
                global_step
            )

        print("Training wird fortgesetzt")
        print("Nächste Epoche:", start_epoch)

    else:

        if run_dir.exists():

            raise RuntimeError(
                "Laufordner existiert bereits"
            )

        run_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        if phase == "main":

            save_json(
                config_path,
                {
                    "config": config,
                    "provenance": [provenance]
                }
            )

            add_event(
                run_dir,
                "start",
                0,
                0
            )

        else:

            save_json(
                config_path,
                config
            )

        set_seed(args.seed)

    # Trainingsschleife

    epoch = start_epoch

    try:

        for epoch in range(
            start_epoch,
            args.stop_after + 1
        ):

            print("\n" + "=" * 60)
            print(f"EPOCHE {epoch}/{epochs}")
            print("=" * 60)

            train_loader, order, order_hash = (
                build_train_loader(
                    train_dataset,
                    args.seed,
                    epoch,
                    args.workers
                )
            )

            expected_step = (
                epoch - 1
            ) * steps_per_epoch

            if global_step != expected_step:

                raise RuntimeError(
                    "Globaler Schrittzähler falsch"
                )

            train_metrics = train_one_epoch(
                model,
                train_loader,
                order,
                criterion,
                optimizer,
                device,
                global_step,
                epoch,
                epochs,
                phase
            )

            global_step = train_metrics[
                "global_step"
            ]

            verify_optimizer_steps(
                model,
                optimizer,
                global_step
            )

            val_start = time.perf_counter()

            val_metrics = validate(
                model,
                val_loader,
                device,
                phase
            )

            val_seconds = (
                time.perf_counter() - val_start
            )

            current_f1 = val_metrics[
                "val_macro_f1"
            ]

            metrics = {
                "epoch": epoch,
                "order_sha256": order_hash,
                **train_metrics,
                **val_metrics
            }

            if phase == "main":

                metrics["val_seconds"] = val_seconds

            history.append(metrics)

            print("\nERGEBNIS DER EPOCHE")

            print(
                "Train Loss:",
                train_metrics["train_loss"]
            )

            print(
                "Val Accuracy:",
                val_metrics["val_accuracy"]
            )

            print(
                "Val Macro-F1:",
                current_f1
            )

            if current_f1 > best_f1:

                best_f1 = current_f1
                best_epoch = epoch

                best_state = cpu_copy(
                    model.state_dict()
                )

                print("Neues bestes Modell")

            checkpoint = {
                "config": config,
                "epoch": epoch,
                "global_step": global_step,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_state": best_state,
                "best_f1": best_f1,
                "best_epoch": best_epoch,
                "history": history,
                "rng_state": get_rng_state()
            }

            # Checkpoint ist maßgeblich
            save_checkpoint(
                latest_path,
                checkpoint
            )

            committed_epoch = epoch
            committed_step = global_step

            save_checkpoint(
                best_path,
                {
                    "state_dict": best_state,
                    "epoch": best_epoch,
                    "val_macro_f1": best_f1,
                    "config": config
                }
            )

            save_json(
                run_dir / "history.json",
                history
            )

            if phase == "main":

                save_training_logs(
                    run_dir,
                    history,
                    steps_per_epoch,
                    global_step
                )

                add_event(
                    run_dir,
                    "epoch_completed",
                    epoch,
                    global_step
                )

            print("Checkpoint gespeichert")

    except BaseException as error:

        if phase == "main":

            add_event(
                run_dir,
                "aborted",
                committed_epoch,
                committed_step,
                interrupted_epoch=epoch,
                error_type=type(error).__name__
            )

        raise

    # Abschlussprüfung

    completed = (
        committed_epoch == epochs
    )

    if phase == "main":

        add_event(
            run_dir,
            "completed" if completed else "paused",
            committed_epoch,
            committed_step
        )

    print("\n" + "=" * 60)
    print("TRAINING - ABSCHLUSS")
    print("=" * 60)

    print("Phase:", phase)
    print("Experiment:", args.experiment)
    print("Seed:", args.seed)

    print("Beste Epoche:", best_epoch)
    print("Beste Val Macro-F1:", best_f1)

    print("Optimizer-Schritte:", global_step)
    print("Ergebnisse:", run_dir)

    print("Oxford-Testbilder verwendet: NEIN")

    if completed:

        print("Lauf vollständig abgeschlossen")

    else:

        print("Lauf pausiert")


if __name__ == "__main__":

    main()