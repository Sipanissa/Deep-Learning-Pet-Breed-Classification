# Station 2: Wissensdestillation und Modellkompression

**Projekt:** Deep Learning for Computer Vision, Master Informatik, Hochschule Bielefeld (Campus Minden)
**Autoren:** Sipan Issa (1161551), Fadi Alturk (50345108)
**Branch:** `station2-compression` · **Stand:** 24.12.2026

Diese Dokumentation fasst den umgesetzten Stand von Station 2 zusammen. Alle Zahlen stammen aus den gespeicherten Ergebnisdateien in `station2/results/` und wurden während des Projekts unabhängig nachgerechnet. Das zugehörige Paper liegt unter `station2/bericht/Meilenstein2_Issa_Alturk.pdf`; kompakte Ergebnistabellen stehen in `station2/results/training/`, `evaluation/` und `efficiency/`.

---

## 1. Zielsetzung

Station 2 untersucht, ob sich das genaueste Modell aus Station 1, ein ViT-B/16 mit LoRA, durch **Logit-Wissensdestillation** (Knowledge Distillation, KD) in ein deutlich kleineres Modell überführen lässt. Das kleine Modell soll dabei nicht nachweisbar an Genauigkeit verlieren, und wir prüfen, wie viel der theoretischen Kompression auf realer Hardware ankommt.

**Forschungsfragen**

| Nr. | Frage |
|---|---|
| F1 | Verbessert KD den Student gegenüber reinem Fine-Tuning mit harten Labels? |
| F2 | Wie nahe kommt der 15,5-mal kleinere Student dem Teacher? |
| F3 | Welchen Einfluss haben Destillationsgewicht α und Temperatur T? |
| F4 | Wie viel der theoretischen Kompression kommt als Latenz, Durchsatz und Speicherersparnis auf CPU und GPU an? |

**Antworten in Kürze**

| Frage | Ergebnis |
|---|---|
| F1 | Ja. Die gewählte Konfiguration E6 ist bei allen drei Seeds signifikant besser als E1 ohne KD (Holm-korrigierter McNemar-Test). |
| F2 | Der Student erreicht 97,33 ± 0,15 % Accuracy, der Teacher 97,10 %. Ein Unterschied ist nicht nachweisbar; formale Gleichwertigkeit ist nicht gezeigt. |
| F3 | Auf der Validierung war T = 8 am besten. Auf dem Test ist kein Unterschied zwischen den KD-Konfigurationen signifikant. |
| F4 | Bei 14-fach weniger MACs ergibt sich eine 9,1-fache CPU- und 2,2-fache GPU-Beschleunigung (b = 1) sowie 4,24-fach weniger GPU-Speicher (b = 16). |

---

## 2. Ausgangslage und Teacher aus Station 1

**Teacher** ist der in Station 1 auf der Validierung gewählte ViT-B/16 mit LoRA (Rang 4, Epoche 1). Er wird in Station 2 nicht weiter trainiert.

| Merkmal | Wert |
|---|---|
| Checkpoint | `results/20261106T110038Z_15000/seed_42/vit_b16_lora_r4/best_lora.pt`, SHA-256 `d5455044…b2557` |
| Inhalt | nur LoRA-Matrizen und Klassifikationskopf (155.146 Parameter); der Backbone kommt aus `ViT_B_16_Weights.IMAGENET1K_V1` (`vit_b_16-c867db91.pth`) |
| LoRA | Rang 4 auf Query und Value aller 12 Schichten, **LoRA-α = 16** (Skalierung 4,0), Dropout 0,1 |
| Parameter | 85.953.802 (LoRA getrennt, „T1“); 85.806.346 nach Einrechnen von LoRA („T2“) |
| Validierung | Accuracy 97,16 %, Macro-F1 0,9773 |
| Oxford-Test (Station 1, einmalig) | 970/999 richtig, Accuracy 97,10 %, Macro-F1 0,9710 |

**Wichtiger Hinweis zum Laden:** In `src/vit_lora.py` steht für Rang 4 die Voreinstellung LoRA-α = 8. Der Teacher muss deshalb über `load_lora_checkpoint` geladen werden, das α aus dem Checkpoint liest.

**Prüfung:** 23 von 23 Prüfungen bestanden.
- Die Validierung reproduziert Station 1 **bitgenau**: Accuracy, Macro-F1, Loss, F1 je Klasse und die Konfusionsmatrix.
- Der Fingerabdruck der eingefrorenen Gewichte (`e5967821…`) und der Modellzustand (`3db7d41a…`) entsprechen den Station-1-Protokollen.
- Nach `requires_grad_(False)` und `eval()` hat der Teacher 0 trainierbare Parameter.

**Referenzmodell ResNet18:** vollständig feinabgestimmtes ResNet18 aus Station 1 (11.181.642 Parameter, 10 Epochen), Oxford-Test 929/999 (92,99 %). Teacher und ResNet18 sind Einzelläufe mit eigenem Budget. Sie dienen als Referenzen und gehören nicht zum kontrollierten Vergleich.

---

## 3. Technische Implementierung

### 3.1 Umgebung

| Komponente | Version |
|---|---|
| Rechner | AMD Ryzen 7 5700X (8 Kerne), AMD Radeon RX 6600 (8 GB), 15,9 GB RAM, Windows 11 |
| Python | 3.11.9 |
| PyTorch | torch 2.4.1+cpu, torchvision 0.19.1+cpu, torch-directml 0.2.5.dev240914 |
| Student-Bibliothek | timm 1.0.32, safetensors 0.8.0 (installiert mit Constraint-Datei, die torch festhält) |
| Weitere | numpy 2.4.6, pillow 12.3.0, scipy 1.17.1, matplotlib 3.11.2 |

Die Versionen stehen in `station2/requirements.txt`. Der Paketstand vor und nach der timm-Installation ist in `station2/configs/` gesichert.

### 3.2 Student

**DeiT-Tiny/16** (`deit_tiny_patch16_224.fb_in1k`, ohne Destillations-Token), ImageNet-1k-Gewichte aus timm.
- Gewichtsdatei `model.safetensors`, SHA-256 `21d4764d…407c9e`, Lizenz Apache-2.0.
- Neuer Kopf `Linear(192, 10)`, alle 5.526.346 Parameter trainierbar.
- Geladen offline über `pretrained_cfg_overlay`, damit genau die geprüfte Datei verwendet wird.

**Modellwahl:**
- DeiT-Tiny hat dieselbe Patch-Größe 16, dieselbe Eingabe 224 × 224 und dieselben 197 Token wie der Teacher.
- Er ist auf ImageNet-1k vortrainiert und für Training mit Destillation entworfen.
- Die destillierte DeiT-Variante wurde bewusst nicht gewählt, weil sie bereits mit einem fremden Teacher (RegNet) trainiert ist.

### 3.3 DirectML-Besonderheiten

| Problem | Lösung | Nachweis |
|---|---|---|
| Der Backward der Patch-Faltung (Conv2d 3 → 192, Kern 16) ist auf DirectML extrem langsam: 8,6 Bilder/s | Für das Training wird die Faltung mathematisch gleichwertig als Zerlegung in Patches plus `F.linear` gerechnet (**Linear-Variante**), mit denselben Parametern | Logits max. 8,9·10⁻⁷, Gradienten rel. max. 3,7·10⁻⁶ Abweichung; 170 statt 8,6 Bilder/s bei Batch 32 |
| `lerp` läuft auf DirectML auf der CPU | `AdamWNoLerp` aus Station 1 | auf der CPU identisch mit `torch.optim.AdamW` |
| `xlogy` (in `F.kl_div`) wird nicht unterstützt | KL-Divergenz von Hand berechnet | gegen `F.kl_div(..., reduction="batchmean")` ≤ 1,9·10⁻⁶ |
| Fused Attention von timm | `TIMM_FUSED_ATTN=0` | gleiche Rechenwege auf CPU und GPU |

Für die Effizienzmessung werden dieselben Gewichte in die originale Faltung geladen (**Conv-Variante**, „E6 conv“). Beide Varianten haben dieselben MACs. Ihre Logits weichen um höchstens 1,9·10⁻⁶ voneinander ab; wegen anderer Summationsreihenfolge sind sie **nicht bitgleich**.

### 3.4 Quellcode (`station2/src/`)

| Datei | Aufgabe |
|---|---|
| `student_deit.py` | DeiT-Tiny aufbauen, Linear-Patch-Projektion, Startzustände je Seed erzeugen |
| `precompute_teacher_logits.py` | Teacher laden und einfrieren, Logits für alle Trainingsbilder berechnen |
| `dataset_kd.py` | Datensatz mit Teacher-Logits und Prüfung der Zuordnung |
| `kd_loss.py` | KD-Verlust nach Gl. (1) |
| `train_student.py` | Training E1–E6 (Pilot- und Hauptphase), Lernratenplan, Fortsetzen, Protokolle |
| `evaluate_student.py` | Neuvalidierung, einmaliger Oxford-Test, McNemar/Holm, Bootstrap |
| `analyse_ergebnisse.py` | ergänzende Auswertung B2–B6 und Diagramme D1–D10 aus gespeicherten Ergebnissen |
| `measure_efficiency.py` | Modelllader, LoRA-Einrechnung (T2), statische Kennzahlen (Parameter, Größe, MACs) |
| `benchmark_efficiency_haupt.py` | Laufzeit-Hauptmessung (112 Blöcke) |
| `benchmark_gpu_memory.py` | GPU-Speichermessung (56 Blöcke) |

Die Station-1-Module (`vit_lora`, `pet_dataset`, `train_vit_lora`, `train_resnet18_adaptation`, `evaluate_station1_oxford_test`) werden nur importiert und nicht verändert.

---

## 4. Datensatz und Vorverarbeitung

Datensatz und Splits sind unverändert aus Station 1 übernommen (Variante `20261106T110038Z_15000`).

| Split | Bilder | Herkunft | SHA-256 der CSV |
|---|---:|---|---|
| Training | 12.768 | 4.898 Originale aus sieben Quellen und 7.870 offline augmentierte Bilder | `48db8962…de08c` |
| Validierung | 1.233 | Catza 744, Stanford Dogs 186, Oxford 182, ImageNet 55, Openverse 36, Open Images 30 | `4f4a266f…e6819` |
| Oxford-Test | 999 | nur Oxford-IIIT Pet, 100 je Klasse (Keeshond 99) | `158e85fc…74355` |

**Klassen (Index 0–9):** British Shorthair, Russian Blue, Persian, Ragdoll, Bengal, Samoyed, Pomeranian, Keeshond, Great Pyrenees, Newfoundland.

**Vorverarbeitung** für Teacher und Student identisch: `ViT_B_16_Weights.IMAGENET1K_V1.transforms()`, also Skalierung auf 256 Pixel (bilinear), mittiger Zuschnitt 224 × 224 und ImageNet-Normalisierung. Es gibt keine Online-Augmentation. Bewusst nicht verwendet wird die DeiT-Voreinstellung (bicubic, `crop_pct` 0,9), damit beide Modelle denselben Eingabetensor erhalten.

**Verteilungsunterschiede:** Die Validierung besteht zu 60 % aus Catza und nur zu 15 % aus Oxford, der Test zu 100 % aus Oxford. Die Klassen sind in der Validierung ungleich verteilt (z. B. 53 Keeshond gegen 258 Ragdoll). Deshalb ist die **Macro-F1** das Auswahlkriterium. Die Folgen des Domain-Shifts werden in Abschnitt 8.4 ausgewertet.

---

## 5. Versuchsdesign und Knowledge Distillation

### 5.1 Verlustfunktion

Mit Student-Logits z_s, Teacher-Logits z_t, Label y und Softmax σ:

```text
L = (1 − α) · CE(z_s, y) + α · T² · KL( σ(z_t / T) ‖ σ(z_s / T) )
```

- Die Cross-Entropy wird bei T = 1 gerechnet. Die KL-Divergenz wird über den Batch gemittelt (`batchmean`).
- Die Gradienten des KL-Terms nach z_s skalieren für große T näherungsweise mit 1/T². Der Faktor T² gleicht das aus, sodass α das Verhältnis beider Terme bei jeder Temperatur ähnlich steuert (Hinton et al., 2015).
- Die Teacher-Logits werden mit `detach()` abgetrennt; der Teacher erhält keinen Gradienten.
- **Destillations-α ist nicht dasselbe wie LoRA-α.** LoRA-α skaliert die LoRA-Korrektur des Teachers und ist fest 16. Das Destillations-α (`kd_alpha`) gewichtet den KD-Term.

### 5.2 Experimente

| Exp. | Destillations-α | T | Zweck |
|---|---:|---:|---|
| E1 | 0 | – | reines Fine-Tuning (Baseline) |
| E2 | 0,25 | 4 | Variation von α |
| E3 | 0,50 | 4 | Variation von α bzw. T |
| E4 | 0,75 | 4 | Variation von α |
| E5 | 0,50 | 2 | Variation von T |
| E6 | 0,50 | 8 | Variation von T |

Jede Konfiguration lief mit den Seeds **42, 123 und 2026**, insgesamt **18 Hauptläufe**.

### 5.3 Vorberechnete Teacher-Logits

Die Teacher-Logits wurden einmalig für die 12.768 Trainingsbilder berechnet: rohe Logits in FP32, ohne Temperatur, gespeichert am CSV-Index. Dieselben Logits dienen für T = 2, 4 und 8.

| Prüfung | Ergebnis |
|---|---|
| Cache `train_logits.pt` | SHA-256 `c9089c23…94273`, 12.768 × 10, alle Werte endlich |
| Zuordnung | Pfade, Labels und Bild-Prüfsummen zeilenweise gleich `train.csv`; keine Überschneidung mit Validierung oder Test |
| Neuberechnung von 64 Bildern | max. Abweichung 5,1·10⁻⁶ (Toleranz 10⁻³), argmax 64/64 gleich |
| Teacher auf dem Training | 99,58 % richtig (53 Fehler, alle bei Katzen; am häufigsten Persian → Ragdoll, 27) |

**Weichheit der Zielverteilungen:**

| T | mittlere Höchstwahrscheinlichkeit | mittlere Entropie (Maximum ln 10 = 2,303) |
|---:|---:|---:|
| 1 | 0,987 | 0,051 |
| 2 | 0,898 | 0,462 |
| 4 | 0,555 | 1,602 |
| 8 | 0,278 | 2,157 (94 % des Maximums) |

Der Cache bleibt lokal und ist nicht in Git, weil die Pfade ImageNet-Dateinamen enthalten.

### 5.4 Kontrollierter Vergleich

- **Gleiche Startgewichte je Seed:** `student_init_seed<N>.pt` mit vortrainiertem Backbone und je Seed initialisiertem Kopf (SHA-256 42: `926b5d31…`, 123: `5b016a22…`, 2026: `9334f721…`). Alle sechs Experimente eines Seeds laden dieselbe Datei.
- **Gleiche Datenreihenfolge je Seed:** Die Permutation hängt nur von Seed und Epoche ab (Generator-Seed `seed + 10.000 · Epoche`); ihre SHA-256 wird je Epoche protokolliert.
- **Gleiche Pipeline:** E1 lädt die Logits ebenfalls, nutzt sie aber nicht. Dropout und Drop Path sind 0; der Forward verbraucht keine Zufallszahlen.
- Die Experimente unterscheiden sich damit **nur im Verlust**.

### 5.5 Trainingseinstellungen (Hauptläufe)

| Größe | Wert |
|---|---|
| Epochen | 20, fest für alle 18 Läufe, kein Early Stopping |
| Batch | 32 (399 Schritte je Epoche, 7.980 insgesamt) |
| Optimizer | `AdamWNoLerp`, β = (0,9; 0,999), ε = 10⁻⁸ |
| Lernrate | Backbone 10⁻⁴, Kopf 10⁻³ |
| Weight Decay | 0,05 auf Gewichtsmatrizen; 0 auf Bias, LayerNorm, `pos_embed`, `cls_token` (vier Parametergruppen) |
| Lernratenplan | je Schritt: lineares Aufwärmen in Epoche 1 von 1 % auf 100 % (Schritt 0 bis 398), danach Kosinus-Abfall auf exakt 10⁻⁶ in Schritt 7.979 |
| Regularisierung | kein Label Smoothing, kein Mixup/CutMix, kein Random Erasing |
| Präzision, Gerät | FP32, DirectML, `num_workers` 0 |
| Checkpoint | `best.pt` = Epoche mit der höchsten Val-Macro-F1 (bei Gleichstand die frühere; F1 in float64) |

---

## 6. Pilottraining und Haupttraining

### 6.1 Pilottraining

Vier Pilotläufe mit je 3 Epochen (E1 dreimal, E3 einmal, Seed 42). Sie nutzen nur Training und Validierung und gehen nicht in die Auswertung ein.

| Befund | Ergebnis |
|---|---|
| Wiederholung und Fortsetzen nach Abbruch | **bitgleich**: Gewichte, AdamW-Zustand, `best.pt`, Vorhersagen, Metriken. Das Training ist in dieser Konfiguration (DirectML, Batch 32, Worker 0) deterministisch |
| KD-Verlust | Formel, Epochenmittel und echter Batch stimmen mit der Referenz überein |
| Datenlecks | keine |
| Laufzeit | ≈ 133 s je Epoche, ≈ 95 Bilder/s |

**Notwendige Änderungen vor den Hauptläufen:**
- Die Epochenzahl war fest auf 3 eingestellt und bestimmte den Kosinus-Plan.
- Die Ablage der Hauptläufe war nicht von den Pilotläufen getrennt.
- Lernraten je Schritt und Unterbrechungen wurden nicht protokolliert.
- Versionen, Gerät und Git-Stand fehlten in der Konfiguration.

Umgesetzt wurde eine Trennung `--phase pilot|main`, bei der der Pilot unverändert reproduzierbar bleibt. Dazu kamen das Lernratenprotokoll (`lr_schedule.csv`), ein Ereignisprotokoll (`events.json`) und ein Provenienzblock.

**Methodische Abweichung:** Im Pilot begann das Aufwärmen bei 1/399 ≈ 0,25 % statt bei den geplanten 1 % der Lernrate. Für die Hauptläufe gilt der geplante Start bei 1 %. Ein erneuter Pilotlauf (P5) mit dem geänderten Code war bitgleich zu P1, `best.pt` sogar bytegleich.

### 6.2 Haupttraining

| Prüfung | Ergebnis |
|---|---|
| Vollständigkeit | 18/18 Läufe mit 20 Epochen und 7.980 Optimizer-Schritten; je Lauf genau 7 Dateien (`best.pt`, `latest.pt`, `history.json`, `run_config.json`, `events.json`, `lr_schedule.csv`, `training_log.csv`) |
| Startprüfungen | alle Prüfsummen (CSV, Cache, Startzustand, Teacher, DeiT-Gewichte) in allen 18 Läufen gleich |
| Datenreihenfolge | je Seed in allen 6 Experimenten identisch, neu berechnet bestätigt |
| Lernratenplan | 18/18 Protokolle mit 7.980 Zeilen, bitgleich zur Neuberechnung; Endwert exakt 10⁻⁶ |
| Neuvalidierung aller `best.pt` | 18/18 reproduzieren ihre Validierungsvorhersagen bitgleich |
| Fortsetzen | nur E1/Seed 42 (zwei geplante Abnahmetests), sonst ohne Unterbrechung |
| Laufzeit | ≈ 45–48 min Training je Lauf, ≈ 13,8 h für alle 18 (bereinigt) |

**Auffälligkeit:** Bei E1/Seed 42 ging der Rechner in Epoche 18 für etwa 2 h 12 min in den Standby. Nur die **Zeitmessung** dieser Epoche ist ungültig. Trainingsverlust, Zustände und die Reproduktion der Epochen 11 und 20 sind unauffällig, deshalb bleibt der Lauf in der Auswertung. Danach wurde der Standby deaktiviert.

---

## 7. Validierung und Auswahl der besten Konfiguration

**Auswahlregel (vor dem Training festgelegt):** Gewählt wird die KD-Konfiguration mit der höchsten mittleren Val-Macro-F1 über die drei Seeds. Bei einer Differenz unter 0,001 entscheidet die kleinere Standardabweichung.

| Exp. | α | T | Val-Macro-F1 (Mittel ± SD) | Val-Accuracy | beste Epochen |
|---|---:|---:|---|---|---|
| E1 | 0 | – | 0,9459 ± 0,0091 | 94,94 ± 0,66 % | 11 / 14 / 17 |
| E2 | 0,25 | 4 | 0,9646 ± 0,0009 | 96,43 ± 0,14 % | 5 / 16 / 14 |
| E3 | 0,50 | 4 | 0,9638 ± 0,0040 | 96,40 ± 0,26 % | 12 / 14 / 3 |
| E4 | 0,75 | 4 | 0,9675 ± 0,0003 | 96,65 ± 0,05 % | 5 / 13 / 13 |
| E5 | 0,50 | 2 | 0,9625 ± 0,0009 | 96,27 ± 0,16 % | 17 / 5 / 17 |
| **E6** | **0,50** | **8** | **0,9691 ± 0,0002** | **96,81 ± 0,05 %** | 13 / 13 / 14 |
| Teacher | – | – | 0,9773 | 97,16 % | – |

**Ergebnis:** **E6 (α = 0,5, T = 8).**
- Der Vorsprung vor E4 beträgt 0,0017; das ist kein Gleichstand.
- Gepaart liegt E6 bei allen drei Seeds vor E4. Das entspricht nur 1–3 Validierungsbildern je Seed.
- Die Auswahl ist in `results/auswertung_validierung/auswahl.json` (`00de5fb9…`) und im Checkpoint-Manifest (`e358e556…`) eingefroren, bevor der Test lief.

**Weitere Befunde auf der Validierung:**
- KD verbessert die Val-Macro-F1 in **allen 15** gepaarten Vergleichen mit E1, im Mittel um +0,017 bis +0,023.
- Die Streuung über die Seeds sinkt von 0,0091 (E1) auf 0,0002–0,0040.
- Die Lücke zwischen Trainings- und Validierungs-Accuracy wird um 1,5–2,0 Prozentpunkte kleiner.
- E1 erkennt ab Epoche 12 alle Trainingsbilder, sein Validierungsverlust ist schon in Epoche 1–2 minimal. KD wirkt hier deutlich regularisierend.
- Bei T = 4 lag α = 0,75 bei allen Seeds vorn. Bei α = 0,5 war T = 8 bei allen Seeds besser als T = 2 und T = 4. T = 8 ist allerdings der größte untersuchte Wert.
- E6 schließt im Mittel der Anteile je Seed **72,1 %** der Macro-F1-Lücke zwischen E1 und Teacher. Aus den Mittelwerten berechnet sind es 73,9 %.

**Korrektur:**
- In einer ersten Auswertung waren 16 der 18 siebenstelligen F1-Werte in der 6./7. Nachkommastelle falsch, weil die letzte Stelle von Hand ergänzt worden war; die größte Abweichung war 1,1·10⁻⁶.
- Die Werte wurden aus den Dateien korrigiert. Auswahl und Rangfolge waren davon nicht betroffen.

---

## 8. Oxford-Test und statistische Auswertung

### 8.1 Durchführung

Der Test lief **einmalig** am 23.12.2026 (00:47–00:49 UTC), erst nach der eingefrorenen Auswahl, für alle 18 Checkpoints.

- **Schutz vor Wiederholung:** Ein Freigabesatz ist Pflicht. Ein bereits vorhandener Ausgabeordner sperrt den Start, und auch ein Abbruch sperrt eine Wiederholung.
- **Zuordnung:** Die 999 Bilder werden über `image_id` und die SHA-256 jedes Bildes zugeordnet.
- **Referenzen:** Teacher und ResNet18 werden aus ihren gespeicherten Station-1-Vorhersagen ausgewertet und nicht erneut getestet.
- **Gewichte:** `state_sha256` war vor und nach der Inferenz gleich dem Manifest.
- **Provenienz:** Paketversionen, GPU und Skript-Prüfsumme (`evaluate_student.py` `ce53c1f0…`) wurden vor dem Lesen der Testbilder protokolliert.
- **Nachrechnung:** Alle Kennzahlen, die 42 McNemar-Tests und die 42 Bootstrap-Intervalle ließen sich aus den gespeicherten Vorhersagen exakt nachrechnen.

Bei der Prüfung des Auswerteskripts vor dem Test wurde kein Fehler gefunden, der falsche Ergebnisse erzeugt hätte. Zwei Punkte wurden vorher ergänzt bzw. ausgelagert:
- Die Provenienzangaben wurden vor dem Test ergänzt.
- Fehlende beschreibende Auswertungen (Wilson- und Bootstrap-Intervalle je Lauf, Differenzen über Seeds, Vergleich Validierung–Test) wurden **nach** dem Test ausschließlich aus den gespeicherten Ausgabedateien berechnet (`analyse_ergebnisse.py`, Ergebnisse in `results/oxford_test_auswertung/`). Neue Hypothesentests gab es dabei nicht.

### 8.2 Ergebnisse

| Modell | richtig (Seeds 42 / 123 / 2026) | Accuracy | Macro-F1 | Übereinstimmung mit Teacher |
|---|---|---|---|---|
| E1 | 957 / 949 / 952 | 95,36 ± 0,40 % | 0,9535 ± 0,0041 | 94,76 ± 0,64 % |
| E2 | 967 / 973 / 969 | 97,06 ± 0,31 % | 0,9707 ± 0,0030 | 96,63 ± 0,25 % |
| E3 | 974 / 972 / 961 | 97,00 ± 0,70 % | 0,9700 ± 0,0069 | 96,60 ± 0,40 % |
| E4 | 968 / 975 / 966 | 97,06 ± 0,47 % | 0,9707 ± 0,0047 | 96,93 ± 0,59 % |
| E5 | 971 / 965 / 966 | 96,83 ± 0,32 % | 0,9684 ± 0,0032 | 96,76 ± 0,12 % |
| **E6** | **974 / 971 / 972** | **97,33 ± 0,15 %** | **0,9733 ± 0,0015** | 97,13 ± 0,21 % |
| Teacher | 970 | 97,10 % [95,86; 97,97] | 0,9710 [0,9604; 0,9809] | – |
| ResNet18 | 929 | 92,99 % [91,24; 94,42] | 0,9286 [0,9115; 0,9435] | – |

Mittelwert ± Standardabweichung über drei Seeds (ddof = 1). In Klammern: 95-%-Wilson-Intervall (Accuracy) bzw. Bootstrap-Intervall (Macro-F1).

### 8.3 Statistische Tests

**Vorab festgelegt:** exakter McNemar-Test je Seed auf den Vorhersagen, Holm-Korrektur innerhalb von sechs Familien. Dazu kommen gepaarte Bootstrap-Intervalle der Macro-F1-Differenz (2.000 Ziehungen, Seed 42); sie sind beschreibend und nicht korrigiert.

| Familie | Vergleich | signifikant (Holm) | Kernzahlen |
|---|---|---:|---|
| **A (primär)** | E6 gegen E1 | **3/3** | p_Holm = 0,0024 / 0,0009 / 0,0024; diskordante Paare 22:5, 29:7, 28:8 |
| B | E6 gegen Teacher | 0/3 | p_Holm = 1,0; Paare 15:11, 12:11, 15:13; alle Intervalle enthalten 0 |
| C | E2–E6 gegen E1 | 7/15 | alle 15 Richtungen zugunsten KD; durchgängig nur E6 |
| D | α bei T = 4 | 0/9 | – |
| E | T bei α = 0,5 | 0/9 | – |
| F | E6 gegen ResNet18 | 3/3 | p_Holm ≤ 4,2·10⁻⁹ |

**Aus den Vorhersagen abgeleitet:** Über die drei Seeds sinkt die Zahl der Fehler von 139 (E1) auf 80 (E6). Je Seed erkennt E6 im Mittel 19,7 Bilder mehr als E1 (+17 / +22 / +20), 2,3 Bilder mehr als der Teacher (+4 / +1 / +2) und 43,3 Bilder mehr als ResNet18.

**Zulässige Aussagen:**
- KD verbessert den Student signifikant (Familie A).
- E6 erreicht eine Leistung **ohne nachweisbaren Unterschied** zum Teacher. „Besser als der Teacher“ ist nicht belegt, und formale Gleichwertigkeit auch nicht, weil kein Äquivalenztest mit vorab festgelegter Grenze geplant war.
- Zwischen den KD-Konfigurationen ist kein Unterschied nachweisbar.

### 8.4 Domain-Shift und Übereinstimmung von Validierung und Test

| Befund | Wert |
|---|---|
| Oxford-Teil der Validierung (182 Bilder) gegen Test | Newcombe-Intervall der Differenz enthält bei allen 19 Modellen die 0 (E6: 97,80 / 98,35 / 97,80 % gegen 97,50 / 97,20 / 97,30 %) |
| Umgewichtung auf die Klassenverteilung des Tests | ändert die Accuracy um höchstens ≈ 0,4 Prozentpunkte |
| Nicht-Oxford-Quellen der Validierung | Students liegen 1–1,8 Prozentpunkte unter dem Oxford-Teil |
| Teacher auf dem Oxford-Teil | 180/182 gegen 178–179 bei E6 |
| Rangfolge Validierung–Test | Spearman ρ = 0,77 (18 Läufe), Kendall τ_b = 0,87 (6 Konfigurationen); E6 hat unter den sechs Konfigurationen auf Validierung und Test den höchsten mittleren Macro-F1-Wert |

**Deutung:**
- Der Unterschied zwischen gesamter Validierung und Test geht eher auf die Bildquelle zurück als auf die Klassenverteilung.
- Die Auswahl hat sich auf dem Test bestätigt. Die Testwerte gelten aber für Oxford-Bilder und sind nicht ohne Weiteres auf Quellen wie Catza übertragbar.
- Gleiche Fotos zwischen den Splits sind per SHA-256 ausgeschlossen, gleiche Tiere nicht.

---

## 9. Modellkompression und Effizienzmessungen

### 9.1 Messaufbau

- **Referenzen:** T2 (LoRA eingerechnet, Vorhersagen unverändert) für den Teacher, **E6 conv** (Seed 42) für den Student. Rechenaufwand und Architektur sind für alle Seeds sowie für E1 und E6 gleich.
- **Bedingungen:** synthetische Eingaben, nur Vorwärtsdurchlauf, FP32, CPU (8 Threads) und GPU über DirectML. Jeder Messblock lief in einem frischen Prozess.
- **Laufzeit:** 112 Blöcke (7 Varianten × 2 Geräte × 4 Batchgrößen × 2 Durchgänge in umgekehrter Reihenfolge). Latenz = Median von 200 Messungen bei b = 1; Durchsatz bei b = 16 über mindestens 5 s. Synchronisation über eine blockierende Kopie der Ausgabe, weil DirectML asynchron rechnet.
- **GPU-Speicher:** 56 Blöcke. Gemessen wird die dedizierte Spitzenbelegung über der Grundlast laut Windows-Leistungszählern, Abtastung ≈ 1 Hz, Phasen P1–P5.
- **Aggregation:** Mittel der beiden Durchgangsmediane, Spanne als Unsicherheit. Faktoren bei Latenz und Speicher Teacher/Modell, beim Durchsatz Modell/Teacher.
- **MACs:** `torch.utils.flop_counter`, 1 MAC = 2 FLOPs.

### 9.2 Ergebnisse

| Kennzahl | Teacher (T2) | E6 conv | Faktor | ResNet18 | Faktor |
|---|---:|---:|---:|---:|---:|
| Parameter [Mio.] | 85,8 | 5,5 | 15,5 | 11,2 | 7,7 |
| FP32-Größe [MB] | 343,2 | 22,1 | 15,5 | 44,8 | 7,7 |
| GMACs | 17,56 | 1,25 | 14,0 | 1,81 | 9,7 |
| Latenz CPU, b = 1 [ms] | 110,6 | 12,2 | 9,1 | 15,6 | 7,1 |
| Latenz GPU, b = 1 [ms] | 17,8 | 8,0 | 2,2 | 2,2 | 8,1 |
| Durchsatz CPU, b = 16 [Bilder/s] | 10,1 | 122,1 | 12,2 | 93,6 | 9,3 |
| Durchsatz GPU, b = 16 [Bilder/s] | 71,5 | 577,6 | 8,1 | 1.468,9 | 20,6 |
| GPU-Speicher, b = 16 [MB] | 4.621 | 1.091 | 4,24 | 547 | 8,45 |
| Oxford-Accuracy [%] | 97,10 | 97,33 ± 0,15 | – | 92,99 | – |

**Einordnung:**
- **Ursachen trennen:** Die geringeren Kosten entstehen durch die kleinere Architektur; E1 und E6 haben denselben theoretischen Rechenaufwand; beide wurden gemessen, ihre Laufzeiten unterscheiden sich nur im Rahmen der Schwankung zwischen den Durchgängen, berichtet wird E6. KD sorgt dafür, dass diese Architektur ihre Genauigkeit erreicht.
- **Anteil der MAC-Reduktion, der ankommt:** CPU-Latenz 65 %, GPU-Durchsatz 58 %, GPU-Latenz nur 16 %, GPU-Speicher 30 %.
- **GPU bei b = 1:** Die geringe Beschleunigung könnte auf eine unvollständige GPU-Auslastung und einen vergleichsweise hohen Anteil fixer Laufzeitkosten zurückzuführen sein; ohne detailliertes Profiling bleibt das eine Hypothese. Auch bei b = 16 erreicht der Teacher rund 2,5 TFLOPS, der Student nur rund 1,4 TFLOPS.
- **Speicher:** Der Bedarf ist mit einer Dominanz der Zwischenergebnisse vereinbar. Beim Teacher machen die Gewichte bei b = 16 nur 7 % der Spitzenbelegung aus.
- **ResNet18** ist auf der GPU 3,6-mal schneller als der Student, aber 4,3 Prozentpunkte ungenauer. Eine mögliche, nicht geprüfte Erklärung sind stark optimierte Faltungen gegenüber nicht fusionierter Attention in torch-directml; die Rangfolge ist daher eher als Eigenschaft dieser Laufzeitumgebung zu lesen als der Architekturen.
- **Linear- gegen Conv-Variante:** Die Conv-Variante ist auf DirectML bei b ≥ 8 um 4–10 % schneller; auf der CPU gibt es keinen konsistenten Unterschied.

### 9.3 Teacher bei b = 32

- Der Teacher belegt 96–98 % der 8.573 MB Grafikspeicher, sein gemeinsamer Systemspeicher steigt um 638–772 MB.
- Die Latenz wird überproportional: Latenz(b32) / (2 · Latenz(b16)) = 1,67–1,87 in der Speichermessung und 1,32–1,84 in der Laufzeitmessung.
- Bei b = 16 und bei allen anderen Modellen tritt das nicht auf.
- Nach der vorab festgelegten Formulierung ist das **vereinbar mit einer speicherbedingten Ursache (Auslagerung), aber kein Nachweis**. Takt, Temperatur und Hintergrundlast wurden nicht erfasst.

### 9.4 Abweichungen, Fehlversuche und Wiederholungen

| Messung | Befund |
|---|---|
| Pilot-Laufzeit (6 Blöcke) | Das ursprüngliche Synchronisationskriterium (asynchroner Block ≤ Einzelmedian) erwies sich für DirectML als ungeeignet: Beim Teacher war der asynchrone Block 2,09-mal langsamer. Der Messplan wurde vor der Hauptmessung geändert: Die Kontrolle wird ebenfalls nach jeder Inferenz synchronisiert, der asynchrone Block bleibt reine Diagnose. Die Pilotdateien bleiben unverändert erhalten |
| Laufzeit-Hauptmessung | S3-Kontrolle mit 20 statt der geplanten 200 Wiederholungen. Zwei Blöcke überschritten dadurch die 5-%-Grenze durch einzelne Unterbrechungen; sie wurden archiviert (`ungueltige_bloecke/`) und einzeln gültig wiederholt (Mediane +4,6 % bzw. −0,3 %). Weitere formale Abweichungen ohne Einfluss auf die Gültigkeit: Abweichung relativ zur Summe statt zur Blockzeit, S3 nicht auf der CPU, geänderte Reihenfolge der Teilmessungen, 100 statt 200 Wiederholungen bei S4, zwei Blöcke vor dem Gesamtlauf einzeln gemessen, Conv-Variante zusätzlich gemessen (112 statt 96 Blöcke) |
| Stabilität | 10 von 56 Blockpaaren weichen zwischen den Durchgängen um mehr als 10 % ab, vor allem Teacher bei b = 32, CPU-Messungen von E1 im zweiten Durchgang und Student auf der GPU bei b = 1 |
| GPU-Speicher | erste Skriptfassung (`1559513d…`) nach Prüfung korrigiert; ausgeführt wurde nur die geprüfte Fassung `fc648048…`. 56/56 Blöcke im ersten Versuch gültig |
| Bedingungen | Hintergrundprogramme belegten 1,4–1,9 GB Grafikspeicher. Während der Messung gab es Benutzereingaben und Sitzungswechsel |
| Speicherzähler | Der Allokator teilt in Stufen zu, die sich etwa verdoppeln; ein Wert ist damit eine obere Schranke mit bis zu Faktor 2 Spielraum |

---

## 10. Wissenschaftliche Interpretation und Limitationen

### 10.1 Interpretation

- **Wirkung von KD:** Der Gewinn ist der robusteste Befund. Er zeigt sich in allen 30 Seed-Paaren auf Validierung und Test und geht mit kleinerer Generalisierungslücke und geringerer Seed-Streuung einher. Das passt zur Deutung von KD als datenabhängige Regularisierung bzw. lernbare Label-Glättung. Belegt ist die Wirkung, nicht der Mechanismus: Ob die Klassenähnlichkeiten in den weichen Zielen oder die bloße Glättung wirken, ließe sich nur mit einem Vergleich gegen gewöhnliche Label-Glättung trennen.
- **α und T:** T = 8 war auf der Validierung am besten, liegt aber am Rand des untersuchten Bereichs. Auf dem Test sind die Unterschiede nicht signifikant; ein allgemein optimaler Wert lässt sich nicht ableiten.
- **Student und Teacher:** Dass ein 15,5-mal kleineres Modell den Teacher erreicht, widerspricht nicht der Literatur zur Kapazitätslücke. Die Aufgabe ist mit zehn Klassen und rund 97 % nahe an der Sättigung, und beide Modelle sind auf ImageNet vortrainiert. Die Übereinstimmung von nur 97,1 % zeigt, dass gleiche Genauigkeit nicht gleiches Verhalten bedeutet.
- **Effizienz:** Parameter und MACs beschreiben die realen Kosten nur unvollständig. Die Kompression wirkt vor allem auf der CPU (122 statt 10 Bilder/s) und bei großen Batches.

### 10.2 Limitationen

| Bereich | Einschränkung |
|---|---|
| Umfang | zehn Rassen, ein Teacher, eine Student-Architektur; α und T nur entlang zweier Achsen mit je drei Werten, T > 8 nicht geprüft |
| Statistik | drei Seeds (nur beschreibende Streuung); Teacher und ResNet18 sind Einzelläufe; 999 Testbilder (95-%-Intervall ≈ ±1 Prozentpunkt); McNemar nimmt unabhängige Bilder an (mehrere Bilder desselben Tieres möglich); kein Äquivalenztest |
| Auswahl | Die Validierung diente zugleich der Auswahl und ist daher leicht optimistisch |
| Daten | Domain-Shift zwischen Entwicklungsdaten und Test zum Teil erkennbar; sechs der zehn Rassen sind ImageNet-Klassen, 35 Testbilder lagen in Station 1 nahe an ImageNet-Bildern (pHash ≤ 10). Das kann die absoluten Werte aller Modelle erhöhen; die identische Initialisierung von E1 und E6 kontrolliert nur einen Teil möglicher Einflussfaktoren |
| Methode | nur Logit-Destillation mit vorberechneten Logits und ohne Online-Augmentation; harte Destillation und Merkmalsdestillation nicht geprüft |
| Effizienz | nur ein Rechner und DirectML, FP32, synthetische Eingaben ohne Bildladen, zwei Durchgänge je Konfiguration; Windows-Speicherzähler messen Zuteilungen des Allokators, nicht Tensorgrößen. Relative Faktoren sind belastbarer als absolute Werte |

---

## 11. Reproduzierbarkeit und Integritätsprüfungen

### 11.1 Prüf- und Referenzwerte

| Objekt | SHA-256 (Anfang) |
|---|---|
| Teacher-Checkpoint `best_lora.pt` | `d5455044f829…` |
| ViT-B/16-Grundgewichte | `c867db91d3e1…` |
| DeiT-Tiny-Gewichte `model.safetensors` | `21d4764d94f6…` |
| `train.csv` / `val.csv` / `test.csv` | `48db896241f0…` / `4f4a266f61fc…` / `158e85fc7cf3…` |
| Teacher-Logit-Cache | `c9089c23ed87…` |
| Startzustände Seed 42 / 123 / 2026 | `926b5d31f6c8…` / `5b016a22…` / `9334f721…` |
| Auswahl `auswahl.json` | `00de5fb9ae81…` |
| Checkpoint-Manifest | `e358e55679f7…` |
| Trainingscode `train_student.py` | `67ffc26211df…` |
| Testskript `evaluate_student.py` | `ce53c1f0e58d…` |
| Auswerteskript `analyse_ergebnisse.py` | `f4756352f91c…` |
| Laufzeit / Speicher: `benchmark_efficiency_haupt.py`, `benchmark_gpu_memory.py`, `measure_efficiency.py` | `c61d6535f03f…`, `fc6480481dd9…`, `eba01e3bd6e4…` |

Jede Ergebnisdatei enthält die Prüfsummen ihrer Eingaben und des ausführenden Codes. Die Protokolle vermerken `git_dirty = true` und den Commit `9e4b780`, weil `station2/` während der Experimente noch nicht versioniert war; der Codestand ist deshalb über die Quellcode-Prüfsummen festgehalten. Die vollständigen Werte stehen in den Protokollen (`run_config.json`, `lauf_protokoll.json`, Blockdateien). `.gitattributes` (`* -text`) verhindert, dass Git Zeilenenden umwandelt; die Prüfsummen bleiben auch nach einem Checkout gleich.

### 11.2 Durchgeführte Integritätsprüfungen

- **Station 1** ist unverändert. Geprüft wurden 21.982 Dateien gegen die Sicherung vom 19.12.2026 sowie `tools/check_project_integrity.py` (ALLES BESTANDEN). Änderungen außerhalb von `station2/` sind nur der Station-2-Block in `.gitignore` und der Verweis auf Station 2 in der Haupt-README.
- **Gewichte:** Teacher und Checkpoints waren vor und nach jeder Validierung, jedem Test und jeder Messung unverändert (`state_sha256`).
- **Nachrechnung:** Alle Ergebnisse wurden aus den Rohdaten unabhängig nachgerechnet: Validierung, Test, Statistik, Laufzeit und Speicher (größte Abweichung ≤ 10⁻⁶).
- **Determinismus:** Pilot-Wiederholungen und das Fortsetzen nach Abbruch sind bitgleich. Die 18 `best.pt` reproduzieren ihre Validierungsvorhersagen bitgleich.
- **Oxford-Test:** genau einmal, nach der eingefrorenen Auswahl; die 49 Ergebnisdateien sind seitdem unverändert.

### 11.3 Ablage

| Ordner | Inhalt | im Repository |
|---|---|---|
| `station2/results/training/` | Konfigurationen, Trainingsverläufe (20 Epochen), beste Epochen, Validierungszusammenfassung | ja |
| `station2/results/evaluation/` | Auswahl von E6, Checkpoint-Manifest, Testergebnisse, McNemar/Holm, Bootstrap- und Konfidenzintervalle, Domain-Shift, Diagramme D1–D10 | ja |
| `station2/results/efficiency/` | Parameter, Größe, FLOPs/MACs, Latenz, Durchsatz, GPU-Speicher, Faktoren, kompakte Messprotokolle | ja |
| `station2/results/init/`, `teacher_logits/`, `main/`, `pilot/` | Startzustände, Logit-Cache, vollständige Trainingsprotokolle und Checkpoints | nein, nur lokal |
| `station2/results/auswertung_validierung/`, `oxford_test/`, `oxford_test_auswertung/` | Originaldateien der Auswahl und des Tests, Vorhersagen je Bild | nein, nur lokal |
| `station2/results/effizienz/`, `effizienz_haupt/`, `effizienz_speicher/` | Pilot- und Rohblöcke der Messungen | nein, nur lokal |

Die lokalen Ordner bleiben an ihrem Ort, weil die Skripte diese Pfade fest verwenden. Die Tabellen in `training/`, `evaluation/` und `efficiency/` sind aus den Originaldateien abgeleitet bzw. bitgleich kopiert und gegen sie geprüft. Eine vollständige Sicherung aller Rohdaten liegt außerhalb des Repositorys.

---

## 12. Ausführungsbefehle

Alle Befehle werden aus dem Projekt-Hauptordner mit der Projektumgebung ausgeführt (`python -B`, ohne `__pycache__`). Die Reihenfolge entspricht dem tatsächlichen Ablauf.

```bash
# 1. Funktionstests und Startzustände je Seed
python -B station2/src/student_deit.py
python -B station2/src/kd_loss.py
python -B station2/src/dataset_kd.py

# 2. Teacher-Logits einmalig vorberechnen
python -B station2/src/precompute_teacher_logits.py

# 3. Pilot (3 Epochen) und Hauptläufe (20 Epochen), je Experiment und Seed
python -B station2/src/train_student.py --phase pilot --experiment E1 --seed 42 --run-name pilot1
python -B station2/src/train_student.py --phase main  --experiment E6 --seed 42
python -B station2/src/train_student.py --phase main  --experiment E6 --seed 42 --resume   # nach Abbruch

# 4. Prüfung und einmaliger Oxford-Test
python -B station2/src/evaluate_student.py --self-test
python -B station2/src/evaluate_student.py --statistics-test
python -B station2/src/evaluate_student.py --validate
python -B station2/src/evaluate_student.py --test --freigabe "OXFORD-TEST FREIGEGEBEN"   # einmalig, danach gesperrt

# 5. Ergänzende Auswertung aus gespeicherten Ergebnissen
python -B station2/src/analyse_ergebnisse.py --self-test
python -B station2/src/analyse_ergebnisse.py --analyse

# 6. Effizienz: statische Kennzahlen, Laufzeit, GPU-Speicher
python -B station2/src/measure_efficiency.py --self-test
python -B station2/src/measure_efficiency.py --static
python -B station2/src/benchmark_efficiency_haupt.py --static
python -B station2/src/benchmark_efficiency_haupt.py --all
python -B station2/src/benchmark_gpu_memory.py --prepare
python -B station2/src/benchmark_gpu_memory.py --all
```

**Hinweise:**
- Alle Skripte brechen ab, wenn ihr Ausgabeordner schon existiert; vorhandene Ergebnisse werden nie überschrieben.
- Der Oxford-Test ist abgeschlossen und darf nicht wiederholt werden; der Befehl dokumentiert nur den Ablauf.
- Die Kommentare und Docstrings in `station2/src/` wurden nach Abschluss der Experimente überarbeitet; die Programmlogik ist per AST-Vergleich unverändert. Die Prüfsummen in den Protokollen beziehen sich auf die ursprünglichen Fassungen, die extern gesichert sind.
- `evaluate_student.py` prüft beim Start die Prüfsummen der Trainingsquellen gegen das eingefrorene Manifest. Mit den überarbeiteten Dateien bricht es deshalb ab; ausführbar ist es nur mit den ursprünglichen Fassungen.
- Das Pilotskript der Laufzeitmessung (`benchmark_efficiency.py`) ist nicht mehr enthalten; seine Ergebnisse sind nicht Grundlage der berichteten Werte.
- Für die Effizienzmessungen sollten andere Programme geschlossen und der Standby deaktiviert sein.

---

## 13. Fazit

Logit-Wissensdestillation verbessert DeiT-Tiny bei der Klassifikation von zehn Katzen- und Hunderassen nachweisbar.
- Der allein auf der Validierung gewählte Student (α = 0,5, T = 8) erreicht auf dem unabhängigen Oxford-Test 97,33 ± 0,15 % Accuracy. Ohne KD sind es 95,36 ± 0,40 %; der Unterschied ist bei allen Seeds nach Holm signifikant.
- Vom 15,5-mal größeren Teacher (97,10 %) ist er nicht nachweisbar verschieden.
- Zwischen den KD-Konfigurationen ist auf dem Test kein Unterschied nachweisbar.

Die Kompression kommt nur teilweise als Effizienz an. Bei 14-fach weniger MACs sinkt die Latenz bei b = 1 auf der CPU um den Faktor 9,1 und auf der GPU um den Faktor 2,2; der Durchsatz bei b = 16 steigt um den Faktor 12,2 (CPU) bzw. 8,1 (GPU), und der GPU-Speicher sinkt um den Faktor 4,24. Wie viel ankommt, hängt von Gerät, Batchgröße und Laufzeitumgebung ab.

Offen sind ein Vergleich mit gewöhnlicher Label-Glättung, mehr Seeds, Temperaturen über 8 und Messungen mit fusionierten Attention-Kerneln auf weiterer Hardware.

---

## Hilfsmittel und Quellen

- **Externe Grundlagen:** DeiT-Tiny-Gewichte aus timm (Apache-2.0), ViT-B/16- und ResNet18-Gewichte aus torchvision, Datensatz, Teacher und ResNet18 aus Station 1. Die Literatur ist im Paper zitiert.
- **KI-Unterstützung:** Den KI-Assistenten Claude (Anthropic, über Claude Code) haben wir für Versuchs- und Prüfpläne, die Prüfberichte während des Projekts, die unabhängige Nachrechnung der Ergebnisse, Textentwürfe des Papers und die Abbildungen des Papers genutzt sowie nach Abschluss der Experimente für die Überarbeitung der Kommentare und Docstrings im Code; die Programmlogik blieb dabei unverändert (AST-Vergleich).
- **Verantwortung:** Versuchsplan, Ergebnisse und Texte haben wir geprüft und verantworten sie.
