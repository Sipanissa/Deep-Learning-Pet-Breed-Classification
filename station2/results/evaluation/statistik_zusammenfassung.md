# Ergänzende statistische Auswertung B2–B6

Nur gespeicherte Ergebnisse. Keine neuen Hypothesentests.
95-%-Intervalle je Lauf sind beschreibend; Bilder desselben Tieres können abhängig sein.
Teacher ist ein Einzellauf; drei Seeds erlauben nur beschreibende Seed-Statistik.
Oxford-Validierung ist klein und war Bestandteil der Auswahl. Quelle und Klasse sind in der Gesamtvalidierung gekoppelt.
Der Klassenmix kann den Unterschied beeinflussen, eine kausale Erklärung ist nicht belegt.
Beide Backbones sind auf ImageNet-1k vortrainiert.
Quotienten > 1 bedeuten beschreibendes Überschreiten, nicht formale Überlegenheit. Holm-McNemar bleibt maßgeblich.
ResNet18-Validierung optional ausgelassen. Effizienzdiagramm D11 folgt separat.

| Split | E6−E1 Macro-F1 Mittel | SD |
|---|---:|---:|
| val | 0.023212 | 0.009011 |
| test | 0.019830 | 0.002603 |

| Split | E6 G Mittel der Anteile | Verhältnis der Mittel | Δ Teacher F1 |
|---|---:|---:|---:|
| val | 0.720865 | 0.738555 | -0.008217 |
| test | 1.153868 | 1.132823 | 0.002325 |

| Modell | Seed | Oxford-Val Acc | Test Acc |
|---|---|---:|---:|
| E6 | 42 | 97.80 % | 97.50 % |
| E6 | 123 | 98.35 % | 97.20 % |
| E6 | 2026 | 97.80 % | 97.30 % |
| Teacher | Referenz | 98.90 % | 97.10 % |

Spearman Gesamt-Val/Test: 0.7729618163054695
Spearman Oxford-Val/Test: 0.7991740868826662
