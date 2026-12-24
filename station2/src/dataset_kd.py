"""Station 2: Trainingsdatensatz mit vorberechneten Teacher-Logits.

Jedes Bild erhält die Logits seines CSV-Index. Beim Laden wird der Cache
zeilenweise gegen die CSV und die Bild-Prüfsummen geprüft.
"""
import sys
import hashlib
from pathlib import Path

import torch

from torch.utils.data import Dataset, DataLoader
from torchvision.models import ViT_B_16_Weights


# Projektpfade

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src"))

from pet_dataset import PetDataset
from pet_dataset import CLASS_NAMES, CLASS_TO_IDX


DATASET_DIR = (
    ROOT
    / "data"
    / "dataset_expansion"
    / "augmented_versions"
    / "20261106T110038Z_15000"
)

TRAIN_CSV = DATASET_DIR / "train.csv"
VAL_CSV = DATASET_DIR / "val.csv"

CACHE_PATH = (
    ROOT
    / "station2"
    / "results"
    / "teacher_logits"
    / "train_logits.pt"
)

EXPECTED_TRAIN_SHA256 = (
    "48db896241f03243b1a3b73339d71cf5ed91d302d95527d9bfe48024993de08c"
)

EXPECTED_CACHE_SHA256 = (
    "c9089c23ed871928de7bf8bb3f463110637de0ebc76f1cfc950f29e04d094273"
)

EXPECTED_TRAIN_SIZE = 12768
EXPECTED_VAL_SIZE = 1233
NUM_CLASSES = 10


# Prüfsummen

def sha256_file(path):

    hasher = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            hasher.update(block)

    return hasher.hexdigest()


def verify_sha256(path, expected):

    actual = sha256_file(path)

    if actual != expected:

        raise RuntimeError(
            f"SHA-256 stimmt nicht: {path}"
        )

    print(f"SHA-256 OK: {path.name}")


# Vorverarbeitung wie beim Teacher (Station 1)

def build_transform():

    return ViT_B_16_Weights.IMAGENET1K_V1.transforms()


# Datensatz mit Teacher-Logits

class KDPetDataset(Dataset):

    """Trainingsbilder mit den Teacher-Logits ihres CSV-Index.

    Die Logits werden über den Index zugeordnet, nie über die Position im Batch.
    """
    def __init__(
        self,
        verify_images=True
    ):

        if Path.cwd().resolve() != ROOT:

            raise RuntimeError(
                "Skript im Projekt-Hauptordner starten"
            )

        print("\nTrainingsdateien werden überprüft...")

        verify_sha256(
            TRAIN_CSV,
            EXPECTED_TRAIN_SHA256
        )

        verify_sha256(
            CACHE_PATH,
            EXPECTED_CACHE_SHA256
        )

        # Gleiche Vorverarbeitung wie beim Teacher
        self.transform = build_transform()

        # Originales Dataset aus Station 1
        self.dataset = PetDataset(
            csv_file=TRAIN_CSV,
            transform=self.transform
        )

        # Teacher-Logits ausschließlich auf CPU laden
        self.cache = torch.load(
            CACHE_PATH,
            map_location="cpu",
            weights_only=True
        )

        self.teacher_logits = self.cache["logits"]
        self.cached_labels = self.cache["labels"]
        self.cached_paths = self.cache["paths"]

        self.verify_cache(
            verify_images=verify_images
        )

    # Cache gegen CSV und Bilddateien prüfen

    def verify_cache(self, verify_images=True):

        """Prüft Prüfsumme, Pfade, Labels und Bild-Prüfsummen des Caches zeilenweise gegen die CSV."""
        print("\nTeacher-Logit-Cache wird überprüft...")

        if len(self.dataset) != EXPECTED_TRAIN_SIZE:

            raise RuntimeError(
                "Falsche Anzahl an Trainingsbildern"
            )

        if self.teacher_logits.shape != (
            EXPECTED_TRAIN_SIZE,
            NUM_CLASSES
        ):

            raise RuntimeError(
                "Falsche Logit-Form"
            )

        if self.teacher_logits.dtype != torch.float32:

            raise RuntimeError(
                "Teacher-Logits sind nicht float32"
            )

        if not torch.isfinite(
            self.teacher_logits
        ).all():

            raise RuntimeError(
                "Teacher-Logits enthalten ungültige Werte"
            )

        if self.cache["class_names"] != CLASS_NAMES:

            raise RuntimeError(
                "Klassenreihenfolge stimmt nicht"
            )

        if (
            self.cache["train_sha256"]
            != EXPECTED_TRAIN_SHA256
        ):

            raise RuntimeError(
                "Trainings-CSV passt nicht zum Cache"
            )

        if (
            self.cache["preprocessing"]
            != repr(self.transform)
        ):

            raise RuntimeError(
                "Vorverarbeitung stimmt nicht"
            )

        if len(self.cached_paths) != len(self.dataset):

            raise RuntimeError(
                "Anzahl der Pfade stimmt nicht"
            )

        if self.cached_labels.shape != (
            len(self.dataset),
        ):

            raise RuntimeError(
                "Label-Form stimmt nicht"
            )

        if self.cached_labels.dtype != torch.long:

            raise RuntimeError(
                "Falscher Label-Datentyp"
            )

        image_hashes = self.cache["image_sha256"]

        if len(image_hashes) != len(self.dataset):

            raise RuntimeError(
                "Anzahl der Bild-Prüfsummen stimmt nicht"
            )

        print("Logit-Form: OK")
        print("Logit-Datentyp: OK")
        print("Klassenreihenfolge: OK")
        print("Vorverarbeitung: OK")

        # Jede CSV-Zeile mit dem Cache vergleichen
        for index, sample in enumerate(
            self.dataset.samples
        ):

            expected_path = sample["path"]

            expected_label = CLASS_TO_IDX[
                sample["breed"]
            ]

            if self.cached_paths[index] != expected_path:

                raise RuntimeError(
                    f"Bildpfad falsch bei Index {index}"
                )

            if (
                self.cached_labels[index].item()
                != expected_label
            ):

                raise RuntimeError(
                    f"Label falsch bei Index {index}"
                )

            if verify_images:

                actual_hash = sha256_file(
                    Path(expected_path)
                )

                if actual_hash != image_hashes[index]:

                    raise RuntimeError(
                        f"Bild verändert: {expected_path}"
                    )

            if (index + 1) % 2000 == 0:

                print(
                    f"{index + 1}/{len(self.dataset)} "
                    "Bilder überprüft"
                )

        print("Alle Bildpfade: OK")
        print("Alle Labels: OK")

        if verify_images:

            print("Alle Bild-Prüfsummen: OK")

        print("Teacher-Logit-Cache erfolgreich geprüft")


    def __len__(self):

        return len(self.dataset)


    def __getitem__(self, index):

        """Liefert Bild, Label, Teacher-Logits und CSV-Index."""
        image, label = self.dataset[index]

        teacher_logits = self.teacher_logits[index]

        return (
            image,
            label,
            teacher_logits,
            index
        )


# Validierungsdatensatz (ohne Logits)

def build_validation_dataset():

    dataset = PetDataset(
        csv_file=VAL_CSV,
        transform=build_transform()
    )

    if len(dataset) != EXPECTED_VAL_SIZE:

        raise RuntimeError(
            "Falsche Anzahl an Validierungsbildern"
        )

    return dataset


# Funktionstest

def main():

    print("=" * 60)
    print("Station 2 - Knowledge Distillation Dataset")
    print("=" * 60)

    train_dataset = KDPetDataset(
        verify_images=True
    )

    val_dataset = build_validation_dataset()

    print("\nTrainingsbilder:", len(train_dataset))
    print("Validierungsbilder:", len(val_dataset))
    print("Klassen:", NUM_CLASSES)

    print(
        "Validierungs-CSV SHA-256:",
        sha256_file(VAL_CSV)
    )

    # Ein einzelnes Trainingsbild testen
    image, label, logits, index = train_dataset[0]

    print("\n" + "=" * 60)
    print("EINZELBILD-TEST")
    print("=" * 60)

    print("Bildindex:", index)
    print("Bildform:", image.shape)
    print("Klassenindex:", label)
    print("Klasse:", CLASS_NAMES[label])
    print("Teacher-Logits:", logits)
    print("Logit-Form:", logits.shape)

    assert image.shape == (3, 224, 224)
    assert logits.shape == (NUM_CLASSES,)

    assert torch.isfinite(image).all()
    assert torch.isfinite(logits).all()

    print("Einzelbild-Test bestanden")

    # Test: Zuordnung bei zufälliger Reihenfolge

    print("\n" + "=" * 60)
    print("DATALOADER-TEST MIT SHUFFLE")
    print("=" * 60)

    generator = torch.Generator()
    generator.manual_seed(42)

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    images, labels, logits, indices = next(
        iter(train_loader)
    )

    assert images.shape == (32, 3, 224, 224)
    assert labels.shape == (32,)
    assert logits.shape == (32, NUM_CLASSES)
    assert indices.shape == (32,)

    # Zuordnung trotz zufälliger Reihenfolge prüfen
    for position, index in enumerate(indices):

        index = index.item()

        expected_logits = (
            train_dataset.teacher_logits[index]
        )

        expected_label = (
            train_dataset.cached_labels[index]
        )

        assert torch.equal(
            logits[position],
            expected_logits
        )

        assert (
            labels[position].item()
            == expected_label.item()
        )

    print("Batch-Bildform:", images.shape)
    print("Batch-Label-Form:", labels.shape)
    print("Batch-Logit-Form:", logits.shape)
    print("Bildindizes:", indices.tolist())
    print("Shuffle-Zuordnung bestanden")

    # Test: Validierungsbatch

    print("\n" + "=" * 60)
    print("VALIDIERUNGS-TEST")
    print("=" * 60)

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    val_images, val_labels = next(
        iter(val_loader)
    )

    assert val_images.shape == (32, 3, 224, 224)
    assert val_labels.shape == (32,)

    assert torch.isfinite(val_images).all()

    print("Validierungsbilder:", val_images.shape)
    print("Validierungslabels:", val_labels.shape)
    print("Validierungs-Test bestanden")


    print("\n" + "=" * 60)
    print("ABSCHLUSS")
    print("=" * 60)

    print("Trainingsdatensatz: BESTANDEN")
    print("Teacher-Logit-Cache: BESTANDEN")
    print("Bild-Prüfsummen: BESTANDEN")
    print("Bild-Logit-Zuordnung: BESTANDEN")
    print("Klassenreihenfolge: BESTANDEN")
    print("Vorverarbeitung: BESTANDEN")
    print("DataLoader: BESTANDEN")
    print("Shuffle-Test: BESTANDEN")
    print("Validierungsbatch: BESTANDEN")
    print("Oxford-Testbilder verwendet: NEIN")
    print("Kein Modelltraining durchgeführt")


if __name__ == "__main__":

    main()