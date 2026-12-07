# Atari: Mittelpixel gegen Flächenmittel

Der bisherige Benchmark nimmt einen Bildpunkt pro Zelle. Die
Flächenvariante mittelt alle Pixel der Zelle und kann damit auch Objekte
abbilden, die den Abtastpunkt nicht treffen. Beide Varianten verwenden
224 Eingaben (14 × 16) aus demselben Graustufenbild; weder die Belohnung
noch der Trainingsalgorithmus ändern sich.

## Messaufbau

- Basis: `e00ba44e1aeb064ff74f4002e34fb7406f35846b`, dazu die
  Benchmark-Option `--pixel-sampling`.
- Gymnasium 1.4.0, ALE-py 0.12.1, NumPy 2.5.5, CPU, ein BLAS-Thread,
  keine parallelen Benchmarks.
- Je Spiel drei Trainingsseeds (13, 29, 47), zwei Varianten pro Seed,
  je zwölf identische, vom Training getrennte Startseeds pro Paar.
  Beide Varianten verwenden dieselben Zufallsaktionen pro Testseed.
- Gleiches nominelles Trainingszeitbudget (7 s, ohne Profilierung und
  Holdout), `--warmup 12`, höchstens 1.600 Gym-Schritte/Teil-Episode.
  Das ist ein Zeitbudget, kein Budget identischer Fitnessaufrufe.
- Reihenfolge pro Seed: Mitte zuerst bei 13 und 47; Fläche zuerst bei 29.

Vom Verzeichnis oberhalb des Checkouts:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for env in ALE/Pong-v5 ALE/Breakout-v5; do
  for seed in 13 29 47; do
    modes=(center area)
    if [[ "$seed" == 29 ]]; then modes=(area center); fi
    for mode in "${modes[@]}"; do
      timeout --kill-after=3s 66s python -m yane.benchmarks.auto_gym "$env" \
        --seeds "$seed" --train-seconds 7 --max-steps 1600 --holdouts 12 \
        --warmup 12 --pixel-sampling "$mode"
    done
  done
done
```

## Rohe Belohnungen auf den Testepisoden

Mitte und Fläche sind die Mittelwerte des jeweils besten beim Training
gefundenen Netzes, Zufall der gepaarte Kontrollwert. Auswertungen zählen
Profilierung und Training; Auto-Phase ist die gesamte `auto_train()`-Zeit
ohne Testepisoden.

| Spiel | Seed | Mitte | Fläche | Δ Fläche − Mitte | Zufall | Auswertungen (M/F) | Auto-Phase s (M/F) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ALE/Pong-v5 | 13 | -21.00 | -21.00 | +0.00 | -20.33 | 46/46 | 20.4/22.3 |
| ALE/Pong-v5 | 29 | -21.00 | -21.00 | +0.00 | -20.17 | 46/46 | 19.3/24.0 |
| ALE/Pong-v5 | 47 | -21.00 | -21.00 | +0.00 | -20.33 | 46/46 | 18.5/23.9 |
| ALE/Breakout-v5 | 13 | 0.00 | 0.00 | +0.00 | 1.17 | 39/34 | 32.2/31.3 |
| ALE/Breakout-v5 | 29 | 0.00 | 0.00 | +0.00 | 1.25 | 34/34 | 24.2/27.5 |
| ALE/Breakout-v5 | 47 | 0.00 | 0.00 | +0.00 | 1.25 | 34/34 | 25.6/31.3 |

Alle zwölf Läufe wurden abgeschlossen. Auf jedem Holdout erzielten beide
Varianten in Pong −21 und in Breakout 0. Der gepaarte Zufallsagent lag
in allen sechs Paaren darüber. Flächenmittelung allein brachte unter
diesem Budget also keinen messbaren Gewinn. Die Auto-Phase dauerte
mit Flächenmittelung in fünf der sechs Paare länger; das misst den
gesamten Auto-Pfad, nicht isoliert die Kosten des Encoders.
Die Standardvariante bleibt unverändert. Dieses kurze Experiment
schließt einen Nutzen bei längeren Läufen oder anderen Spielen nicht aus.

Die [Rohdaten](2026-12-07_atari_pixel_ab.jsonl) enthalten zusätzlich
Trainingsfitness, Episoden-Seeds und Einzel-Rewards. Als Nächstes lohnt ein
Diagnoselauf für die generische Erkundung: Wie oft variieren zufällig
initialisierte Netze ihre Aktionen, wie viele unterschiedliche Rewards
entstehen im Warmup und wie schnell werden nichttriviale Rewards erreicht?
Das vor einem weiteren Umbau der Pixelverarbeitung messen.
