# Station 2: Wissensdestillation eines LoRA-angepassten ViT-B/16 in DeiT-Tiny

Masterprojekt im Modul *Deep Learning for Computer Vision*, Hochschule Bielefeld (Campus Minden), Praktikum 1, Station 2 (Kompression).

**Autoren:** Sipan Issa, Fadi Alturk

**Paper:** [bericht/Meilenstein2_Issa_Alturk.pdf](bericht/Meilenstein2_Issa_Alturk.pdf) · **Ausführliche Dokumentation:** [bericht/STATION2_DOKUMENTATION.md](bericht/STATION2_DOKUMENTATION.md)

## Ziel

Wir prüfen, ob sich das Modell mit der höchsten Validierungs-Macro-F1 aus Station 1 durch **Logit-Wissensdestillation** (Knowledge Distillation, KD) in ein 15,5-mal kleineres Modell überführen lässt. Die Fragen sind:
- Verliert das kleinere Modell dabei nachweisbar an Genauigkeit?
- Wie viel der theoretischen Kompression kommt auf realer Hardware an?

| Rolle | Modell | Parameter |
|---|---|---:|
| Teacher | ViT-B/16 mit LoRA (Rang 4, LoRA-α 16), eingefroren; für die Messung mit eingerechnetem LoRA („T2“) | 85,8 Mio. |
| Student | DeiT-Tiny/16 (`deit_tiny_patch16_224.fb_in1k`), vollständig feinabgestimmt | 5,5 Mio. |
| Referenz | ResNet18, vollständig feinabgestimmt (aus Station 1) | 11,2 Mio. |

## Daten und Training

**Daten:** Zehn Katzen- und Hunderassen, Splits unverändert aus Station 1.
- 12.768 Trainingsbilder;
- 1.233 Validierungsbilder;
- 999 Bilder im unabhängigen Oxford-IIIT-Pet-Test.

**Verlust:** L = (1 − α) · CE + α · T² · KL(σ(z_t/T) ‖ σ(z_s/T)). Die Teacher-Logits wurden einmalig vorberechnet.

**Experimente:**

| Experiment | E1 | E2 | E3 | E4 | E5 | E6 |
|---|---|---|---|---|---|---|
| Destillations-α | 0 (ohne KD) | 0,25 | 0,50 | 0,75 | 0,50 | 0,50 |
| Temperatur T | – | 4 | 4 | 4 | 2 | 8 |

**Trainingsbedingungen:**
- Jede Konfiguration lief mit den Seeds 42, 123 und 2026, insgesamt **18 Hauptläufe**.
- Je Seed starten alle Experimente mit identischen Gewichten und sehen dieselbe Datenreihenfolge.
- Gemeinsame Einstellungen: 20 Epochen, Batch 32, AdamW (Backbone 10⁻⁴, Kopf 10⁻³, Weight Decay 0,05), eine Epoche lineares Aufwärmen, danach Kosinus-Abfall auf 10⁻⁶, FP32 auf DirectML.

**Auswahl und Test:** Gewählt wird allein nach der mittleren Validierungs-Macro-F1. Danach folgt ein einmaliger Oxford-Test mit exaktem McNemar-Test und Holm-Korrektur.

## Ergebnisse

| Modell | Oxford-Accuracy | Macro-F1 | Parameter | Latenz CPU / GPU (b = 1) | GPU-Speicher (b = 16) |
|---|---:|---:|---:|---:|---:|
| Teacher (T2) | 97,10 % | 0,9710 | 85,8 Mio. | 110,6 / 17,8 ms | 4.621 MB |
| **Student E6** (α 0,5, T 8) | **97,33 ± 0,15 %** | **0,9733 ± 0,0015** | 5,5 Mio. | 12,2 / 8,0 ms | 1.091 MB |
| Student E1 (ohne KD) | 95,36 ± 0,40 % | 0,9535 ± 0,0041 | 5,5 Mio. | gleicher theoretischer Rechenaufwand wie E6 | |
| ResNet18 | 92,99 % | 0,9286 | 11,2 Mio. | 15,6 / 2,2 ms | 547 MB |

**Statistische Aussagen:**
- E6 ist bei allen drei Seeds signifikant besser als E1 (Holm-korrigiert p ≤ 0,0024).
- Gegenüber dem Teacher ist kein Unterschied nachweisbar (p_Holm = 1,0). Formale Gleichwertigkeit ist damit nicht gezeigt.
- Zwischen den KD-Konfigurationen ist auf dem Test kein Unterschied signifikant.

**Effizienz:**
- Bei 14-fach weniger MACs sinkt die Latenz um den Faktor 9,1 auf der CPU und 2,2 auf der GPU.
- Der Durchsatz bei b = 16 steigt um den Faktor 12,2 auf der CPU und 8,1 auf der GPU, der GPU-Speicher sinkt um den Faktor 4,24.
- Wie viel der Kompression ankommt, hängt von Hardware und Laufzeitumgebung ab.

**Grenzen:** drei Seeds, ein Rechner mit DirectML, ein teilweise erkennbarer Domain-Shift zwischen Entwicklungsdaten und Test. Details stehen in Paper und Dokumentation.

## Installation

Vorausgesetzt werden Python 3.11.9 und Windows mit einer DirectML-fähigen GPU.

```bash
python -m pip install -c station2/configs/constraints_torch_directml.txt -r station2/requirements.txt
```

Die Constraint-Datei hält torch, torchvision, torch-directml, numpy und pillow auf den verwendeten Versionen fest.

Station 2 importiert die Module aus `src/` (Station 1). Außerdem braucht sie lokal:
- den Datensatz unter `data/`;
- den Teacher-Checkpoint aus Station 1;
- die ViT-B/16- bzw. DeiT-Tiny-Gewichte (torchvision bzw. timm).

Diese Dateien sind nicht im Repository enthalten.

## Ausführung

Alle Befehle laufen aus dem Projekt-Hauptordner. Kein Skript überschreibt vorhandene Ergebnisse.

```bash
python -B station2/src/student_deit.py                  # Startzustände je Seed
python -B station2/src/precompute_teacher_logits.py     # Teacher-Logits (einmalig)
python -B station2/src/train_student.py --phase main --experiment E6 --seed 42   # je Experiment und Seed
python -B station2/src/evaluate_student.py --validate   # Neuvalidierung der Checkpoints
python -B station2/src/evaluate_student.py --test --freigabe "OXFORD-TEST FREIGEGEBEN"   # einmalig, abgeschlossen
python -B station2/src/analyse_ergebnisse.py --analyse  # Statistik und Diagramme aus gespeicherten Ergebnissen
python -B station2/src/measure_efficiency.py --static   # Parameter, Größe, FLOPs
python -B station2/src/benchmark_efficiency_haupt.py --all   # Laufzeit und Durchsatz
python -B station2/src/benchmark_gpu_memory.py --prepare
python -B station2/src/benchmark_gpu_memory.py --all          # GPU-Speicher
```

**Hinweise zur Reproduzierbarkeit:**
- Die Kommentare und Docstrings in `src/` wurden nach Abschluss der Experimente überarbeitet. Ein AST-Vergleich belegt, dass die Programmlogik unverändert ist.
- Die SHA-256-Prüfsummen in den Ergebnisprotokollen beziehen sich auf die ursprünglichen Fassungen; diese sind extern gesichert.
- `evaluate_student.py` prüft beim Start die Prüfsummen der Trainingsquellen gegen das eingefrorene Manifest und läuft deshalb nur mit den ursprünglichen Fassungen. Der Oxford-Test ist ohnehin abgeschlossen und gesperrt.

## Struktur

```text
station2/
├── src/                 Quellcode (10 Skripte)
├── configs/             Constraint-Datei und Paketlisten der Umgebung
├── results/
│   ├── training/        Konfigurationen, Verläufe aller 20 Epochen, beste Epochen, Validierung
│   ├── evaluation/      Auswahl E6, Manifest, Testergebnisse, McNemar/Holm, Intervalle, Domain-Shift, Diagramme
│   └── efficiency/      Parameter, Größe, FLOPs/MACs, Latenz, Durchsatz, GPU-Speicher, Faktoren, Messprotokolle
├── bericht/
│   ├── STATION2_DOKUMENTATION.md
│   └── Meilenstein2_Issa_Alturk.pdf
├── requirements.txt
└── README.md
```

Vollständige Rohdaten liegen nur lokal und nicht im Repository: Checkpoints, Startzustände, Teacher-Logits, Vorhersagen je Bild und Messblöcke. Die Tabellen in `results/` sind daraus abgeleitet bzw. bitgleich kopiert und gegen die Originale geprüft.

## Code, Quellen und KI-Unterstützung

Code und Ergebnisse zu Station 2 werden im Repository (Ordner `station2/`) bereitgestellt. Externe Quellen sind zitiert; Teacher, ResNet18 und Datensatz stammen aus Meilenstein 1. Claude (Anthropic) haben wir für Planung, Prüfung der Auswertungen, Textentwürfe und Abbildungen genutzt sowie nach Abschluss der Experimente für die Überarbeitung der Kommentare im Code; die Programmlogik blieb dabei unverändert. Ergebnisse und Text haben wir geprüft und verantworten sie.
