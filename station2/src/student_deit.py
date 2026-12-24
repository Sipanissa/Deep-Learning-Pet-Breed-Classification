"""Station 2: DeiT-Tiny-Student aufbauen und Startzustände je Seed erzeugen.

Für das Training auf DirectML wird die Patch-Faltung durch eine gleichwertige
lineare Projektion ersetzt (Linear-Variante). Die Startzustände sind für alle
sechs Experimente eines Seeds identisch.
"""
import os

# Vor dem timm-Import setzen: keine fusionierte Attention, kein Netzzugriff
os.environ["TIMM_FUSED_ATTN"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"

import sys
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml
import timm

from safetensors.torch import load_file


# Pfade und Konfiguration

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT_DIR / "src"))

from pet_dataset import CLASS_NAMES


MODEL_NAME = "deit_tiny_patch16_224.fb_in1k"

MODEL_COMMIT = "80e968688553f219e4a86f940ed945a23709c16f"

WEIGHTS_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--timm--deit_tiny_patch16_224.fb_in1k"
    / "snapshots"
    / MODEL_COMMIT
    / "model.safetensors"
)

EXPECTED_WEIGHTS_SHA = (
    "21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e"
)

INIT_DIR = (
    ROOT_DIR
    / "station2"
    / "results"
    / "init"
)

SEEDS = [42, 123, 2026]

NUM_CLASSES = 10

EXPECTED_PARAMETERS = 5_526_346


# Prüfsummen

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def verify_pretrained_weights():

    if not WEIGHTS_PATH.is_file():

        raise FileNotFoundError(WEIGHTS_PATH)

    actual_sha = sha256_file(WEIGHTS_PATH)

    if actual_sha != EXPECTED_WEIGHTS_SHA:

        raise RuntimeError(
            "Prüfsumme der DeiT-Gewichte stimmt nicht"
        )

    print("DeiT-Gewichte: SHA-256 OK")

    return actual_sha


# Patch-Projektion für DirectML

class PatchProjectionLinear(nn.Module):

    """Patch-Faltung (Kern = Schrittweite = 16) als Zerlegung in Patches plus F.linear.

    Grund: DirectML führt die Rückwärtsrechnung der Faltung sehr langsam aus.
    Die Parameter bleiben gleich; die Logits weichen um etwa 1e-6 ab,
    sind also gleichwertig, aber nicht bitgleich. Gemessen wird die Faltung.
    """
    def __init__(self, conv):

        super().__init__()

        if not isinstance(conv, nn.Conv2d):

            raise TypeError("Conv2d erwartet")

        if (
            conv.in_channels != 3
            or conv.out_channels != 192
            or conv.kernel_size != (16, 16)
            or conv.stride != (16, 16)
            or conv.padding != (0, 0)
            or conv.dilation != (1, 1)
            or conv.groups != 1
            or conv.bias is None
        ):

            raise ValueError(
                "Nicht unterstützte Patch-Projektion"
            )

        # Originalparameter übernehmen
        self.weight = conv.weight

        self.bias = conv.bias

    def forward(self, x):

        batch, channels, height, width = x.shape

        if (
            channels != 3
            or height != 224
            or width != 224
        ):

            raise ValueError(
                "Eingabeform muss B x 3 x 224 x 224 sein"
            )

        # Bild in 16 x 16 Patches zerlegen
        x = x.reshape(
            batch, 3, 14, 16, 14, 16
        )

        # Achsen wie bei der Faltung ordnen (Kanal, Zeile, Spalte je Patch)
        x = x.permute(
            0, 2, 4, 1, 3, 5
        )

        # 196 Patches zu je 3 x 16 x 16 = 768 Werten
        x = x.reshape(
            batch, 196, 768
        )

        x = F.linear(
            x,
            self.weight.reshape(192, 768),
            self.bias
        )

        # Ausgabeform der ursprünglichen Faltung
        x = x.transpose(1, 2).reshape(
            batch, 192, 14, 14
        )

        return x


# Student aufbauen

def build_student(
    pretrained=True,
    optimized=True
):

    """DeiT-Tiny/16 mit neuem Kopf für zehn Klassen; optimized=True setzt die Linear-Variante ein."""
    kwargs = {
        "num_classes": NUM_CLASSES,
        "drop_rate": 0.0,
        "drop_path_rate": 0.0,
        "attn_drop_rate": 0.0
    }

    if pretrained:

        verify_pretrained_weights()

        kwargs["pretrained_cfg_overlay"] = {
            "file": str(WEIGHTS_PATH)
        }

    model = timm.create_model(
        MODEL_NAME,
        pretrained=pretrained,
        **kwargs
    )

    # Linear-Variante einsetzen (nur für das Training auf DirectML nötig)
    if optimized:

        model.patch_embed.proj = (
            PatchProjectionLinear(
                model.patch_embed.proj
            )
        )

    # Vollständiges Fine-Tuning: alle Parameter trainierbar
    model.requires_grad_(True)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    if total_parameters != EXPECTED_PARAMETERS:

        raise RuntimeError(
            f"Falsche Parameterzahl: {total_parameters}"
        )

    if trainable_parameters != total_parameters:

        raise RuntimeError(
            "Nicht alle Student-Parameter sind trainierbar"
        )

    if model.head.in_features != 192:

        raise RuntimeError("Falsche Embedding-Dimension")

    if model.head.out_features != NUM_CLASSES:

        raise RuntimeError("Falsche Anzahl der Klassen")

    return model


# Vortrainierte Gewichte prüfen

def verify_backbone(model):

    original = load_file(
        str(WEIGHTS_PATH),
        device="cpu"
    )

    current = model.state_dict()

    # Der Klassifikationskopf wurde neu initialisiert
    excluded = {"head.weight", "head.bias"}

    original_keys = set(original) - excluded

    current_keys = set(current) - excluded

    if original_keys != current_keys:

        raise RuntimeError(
            "Backbone-Schlüssel stimmen nicht überein"
        )

    for key in original_keys:

        if not torch.equal(
            original[key],
            current[key].cpu()
        ):

            raise RuntimeError(
                f"Backbone-Gewicht stimmt nicht: {key}"
            )

    print("Alle vortrainierten Backbone-Gewichte korrekt")


# Test: Linear-Variante gegen Faltung

def test_patch_projection(model):

    """Vergleicht Linear-Variante und Faltung auf einem synthetischen Batch."""
    projection = model.patch_embed.proj

    generator = torch.Generator()
    generator.manual_seed(42)

    x = torch.randn(
        2, 3, 224, 224,
        generator=generator
    )

    with torch.no_grad():

        original_output = F.conv2d(
            x,
            projection.weight,
            projection.bias,
            stride=16
        )

        optimized_output = projection(x)

    if original_output.shape != optimized_output.shape:

        raise RuntimeError(
            "Falsche Form der Patch-Projektion"
        )

    difference = (
        original_output - optimized_output
    ).abs().max().item()

    print(
        "Patch-Projektion - maximale Abweichung:",
        difference
    )

    if difference > 0.001:

        raise RuntimeError(
            "Patch-Projektion nicht ausreichend genau"
        )

    print("Patch-Projektion bestanden")


# Test auf CPU und DirectML

def test_student(model):

    print("\nStudent-Funktionstest")

    generator = torch.Generator()
    generator.manual_seed(123)

    x = torch.randn(
        2, 3, 224, 224,
        generator=generator
    )

    model.eval()

    with torch.no_grad():

        cpu_logits = model(x)

    if cpu_logits.shape != (2, NUM_CLASSES):

        raise RuntimeError("Falsche CPU-Ausgabeform")

    if not torch.isfinite(cpu_logits).all():

        raise RuntimeError("Ungültige CPU-Logits")

    print("CPU-Test bestanden")

    device = torch_directml.device()

    print("Verwendetes Gerät:", device)

    model = model.to(device)

    with torch.no_grad():

        gpu_logits = model(
            x.to(device)
        ).cpu()

    if gpu_logits.shape != (2, NUM_CLASSES):

        raise RuntimeError("Falsche GPU-Ausgabeform")

    if not torch.isfinite(gpu_logits).all():

        raise RuntimeError("Ungültige GPU-Logits")

    difference = (
        cpu_logits - gpu_logits
    ).abs().max().item()

    print("CPU-GPU-Abweichung:", difference)

    if difference > 0.001:

        raise RuntimeError(
            "CPU-GPU-Abweichung zu groß"
        )

    print("GPU-Test bestanden")

    # Backward-Test ohne Änderung der Gewichte
    model.train()

    model.zero_grad(set_to_none=True)

    labels = torch.tensor(
        [0, 1],
        dtype=torch.long
    ).to(device)

    logits = model(x.to(device))

    loss = F.cross_entropy(
        logits,
        labels
    )

    if not torch.isfinite(loss.detach().cpu()):

        raise RuntimeError("Ungültiger Test-Loss")

    loss.backward()

    for name, parameter in model.named_parameters():

        if parameter.grad is None:

            raise RuntimeError(
                f"Gradient fehlt: {name}"
            )

        if not torch.isfinite(
            parameter.grad.detach().cpu()
        ).all():

            raise RuntimeError(
                f"Ungültiger Gradient: {name}"
            )

    print("Backward-Test bestanden")
    print("Test-Loss:", loss.item())

    # Kein Optimizer-Schritt: der Test darf die Gewichte nicht verändern
    model.zero_grad(set_to_none=True)

    model = model.cpu()

    model.eval()

    return model


# Startzustand je Seed speichern

def save_initial_state(model, seed, directory):

    """Speichert den Startzustand eines Seeds (vortrainierter Backbone, Kopf mit dem Seed initialisiert)."""
    path = (
        directory
        / f"student_init_seed{seed}.pt"
    )

    if path.exists():

        raise FileExistsError(path)

    checkpoint = {
        "model_name": MODEL_NAME,
        "model_commit": MODEL_COMMIT,
        "seed": seed,
        "state_dict": model.state_dict(),
        "weights_sha256": EXPECTED_WEIGHTS_SHA,
        "timm_version": timm.__version__,
        "num_parameters": EXPECTED_PARAMETERS,
        "class_names": list(CLASS_NAMES),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    torch.save(
        checkpoint,
        path
    )

    # Gespeicherten Zustand erneut prüfen
    restored = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if restored["seed"] != seed:

        raise RuntimeError("Falscher Seed")

    if restored["class_names"] != CLASS_NAMES:

        raise RuntimeError("Falsche Klassenreihenfolge")

    for name, tensor in model.state_dict().items():

        if not torch.equal(
            tensor,
            restored["state_dict"][name]
        ):

            raise RuntimeError(
                f"Fehler beim Speichern: {name}"
            )

    file_hash = sha256_file(path)

    hash_path = (
        directory
        / f"student_init_seed{seed}.sha256"
    )

    hash_path.write_text(
        f"{file_hash}  {path.name}\n",
        encoding="utf-8"
    )

    print("Startzustand gespeichert:", path.name)

    return {
        "seed": seed,
        "file": path.name,
        "sha256": file_hash,
        "parameters": EXPECTED_PARAMETERS
    }


# Hauptprogramm

def main():

    print("=" * 60)
    print("Station 2 - DeiT-Tiny Student vorbereiten")
    print("=" * 60)

    if INIT_DIR.exists():

        raise FileExistsError(
            "Startzustände existieren bereits. "
            "Es wird nichts überschrieben."
        )

    verify_pretrained_weights()

    print("timm-Version:", timm.__version__)
    print("Student:", MODEL_NAME)

    temp_dir = INIT_DIR.with_name("init_tmp")

    temp_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    manifest = []

    reference_backbone = None

    previous_heads = []

    for seed in SEEDS:

        print("\n" + "=" * 60)
        print("Seed:", seed)
        print("=" * 60)

        torch.manual_seed(seed)

        model = build_student(
            pretrained=True,
            optimized=True
        )

        verify_backbone(model)

        print(
            "Gesamtparameter:",
            EXPECTED_PARAMETERS
        )

        print(
            "Trainierbare Parameter:",
            EXPECTED_PARAMETERS
        )

        state_before = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }

        # Funktionstest einmal durchführen
        if seed == SEEDS[0]:

            test_patch_projection(model)

            model = test_student(model)

        # Prüfen, dass der Test keine Gewichte verändert hat
        for name, tensor in model.state_dict().items():

            if not torch.equal(
                tensor.cpu(),
                state_before[name]
            ):

                raise RuntimeError(
                    f"Gewicht wurde verändert: {name}"
                )

        # Gleichen vortrainierten Backbone für alle Seeds prüfen
        backbone = {
            name: tensor
            for name, tensor in state_before.items()
            if name not in ("head.weight", "head.bias")
        }

        if reference_backbone is None:

            reference_backbone = backbone

        else:

            for name, tensor in backbone.items():

                if not torch.equal(
                    tensor,
                    reference_backbone[name]
                ):

                    raise RuntimeError(
                        f"Backbone unterscheidet sich: {name}"
                    )

        # Verschiedene Kopf-Initialisierungen prüfen
        head = state_before["head.weight"]

        for other_head in previous_heads:

            if torch.equal(head, other_head):

                raise RuntimeError(
                    "Kopf-Initialisierungen sind identisch"
                )

        previous_heads.append(head.clone())

        manifest.append(
            save_initial_state(
                model,
                seed,
                temp_dir
            )
        )

        del model
        del state_before

    # Metadaten ohne absolute Bildpfade
    manifest_path = temp_dir / "init_manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=4
        ),
        encoding="utf-8"
    )

    # Nur vollständig erzeugte Startzustände freigeben
    temp_dir.rename(INIT_DIR)

    print("\n" + "=" * 60)
    print("ABSCHLUSS")
    print("=" * 60)

    print("Student erfolgreich vorbereitet")
    print("Parameter:", EXPECTED_PARAMETERS)
    print("Seeds:", SEEDS)
    print("3 Startzustände gespeichert")
    print("Backbone für alle Seeds identisch")
    print("Klassifikationsköpfe unterschiedlich")
    print("Kein Optimizer-Step durchgeführt")
    print("Keine Trainings- oder Testbilder verwendet")
    print("Ausgabeordner:", INIT_DIR)


if __name__ == "__main__":
    main()