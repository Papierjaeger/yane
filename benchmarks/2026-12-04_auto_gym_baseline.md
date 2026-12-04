# Gymnasium-Automodus: breite Kurzbaseline (2026-12-04)

Gemessen auf `fd241397d2cd8a081c8dc9526e559ded03fbf7bc` mit zusätzlichem
Fitnessaufruf-Zähler im Benchmark. Die Trainingslogik blieb unverändert. Jeder
Lauf startet mit leerer In-Memory-Knowledge-Base.
Verglichen werden die durch `auto_train()` gefundenen Netze mit Zufallsaktionen,
nicht mit den handkonfigurierten historischen Langzeitläufen.

- Python 3.12.16, Gymnasium 1.4.0, ALE-py 0.12.1, NumPy 2.5.5,
  Box2D 2.3.10, MuJoCo 4.1.0; CPU, Umgebungen nacheinander.
- Drei Trainingsläufe je Umgebung. Je Lauf: ein Trainings-Episoden-Seed,
  zwölf davon getrennte Holdout-Seeds (dieselben für das Netz und den
  Zufallsagenten), sieben Sekunden Trainingsbudget, zwölf Warmup-Genome (Profiler).
- Maximal 1.600 Aktionen pro Episode, falls die Umgebung nicht selbst früher
  terminiert oder abschneidet. Insbesondere Atari-Ergebnisse können aus verkürzten
  Episoden stammen. Externer Timeout: 30 Sekunden für die anderen Umgebungen,
  75 Sekunden für Atari. Atari-Läufe, die zunächst am 30-Sekunden-Timeout
  abbrachen, wurden mit gleichem Trainingsbudget und gleichen Seeds wiederholt.

Vom Elternverzeichnis des Checkouts:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for env in CartPole-v1 Acrobot-v1 Taxi-v4 LunarLander-v3 HalfCheetah-v5 ALE/Pong-v5 ALE/Breakout-v5; do
  for seed in 13 29 47; do
    limit=30s
    if [[ "$env" == ALE/* ]]; then limit=75s; fi
    timeout --kill-after=3s "$limit" python -m yane.benchmarks.auto_gym "$env" \
      --seeds "$seed" --train-seconds 7 --max-steps 1600 --holdouts 12 --warmup 12
  done
done
```

## Rohe Rewards auf getrennten Testepisoden

Mittelwerte über zwölf Testepisoden pro abgeschlossenem Trainingslauf und Agent
(maximal 36 je Umgebung und Agent). „Netz > Zufall“
zählt Trainingsläufe, bei denen der Mittelwert des Netzes höher war als der
Mittelwert des Zufallsagenten auf dessen gepaarten zwölf Episoden.
Die absoluten Werte sind nicht zwischen Umgebungen vergleichbar.

| Umgebung | Netz | Zufall | Netz > Zufall |
|---|---:|---:|---:|
| CartPole-v1 | 144.89 | 26.03 | 3/3 |
| Acrobot-v1 | -500.00 | -499.33 | 0/3 |
| Taxi-v4 | -200.00 | -753.33 | 3/3 |
| LunarLander-v3 | -127.68 | -158.63 | 3/3 |
| HalfCheetah-v5 | -0.13 | -281.62 | 3/3 |
| ALE/Pong-v5 | -21.00 | -20.28 | 0/3 |
| ALE/Breakout-v5 | 0.00 | 1.22 | 0/3 |

## Einzelmessungen

Fitnessaufrufe und Automoduszeit umfassen Profilierung und Training. Die
Gesamtzeit enthält außerdem Prozessstart und Testepisoden.

| Umgebung | Seed | Train-Reward | Netz-Holdout | Zufalls-Holdout | Fitnessaufrufe | Auto s | Gesamt s |
|---|---:|---:|---:|---:|---:|---:|---:|
| CartPole-v1 | 13 | 95.00 | 31.75 | 23.00 | 7375 | 7.04 | 7.36 |
| CartPole-v1 | 29 | 99.00 | 42.42 | 23.08 | 8009 | 7.04 | 7.33 |
| CartPole-v1 | 47 | 435.00 | 360.50 | 32.00 | 7906 | 7.05 | 7.50 |
| Acrobot-v1 | 13 | -500.00 | -500.00 | -498.00 | 233 | 7.87 | 8.84 |
| Acrobot-v1 | 29 | -500.00 | -500.00 | -500.00 | 211 | 8.02 | 9.10 |
| Acrobot-v1 | 47 | -500.00 | -500.00 | -500.00 | 222 | 8.10 | 9.09 |
| Taxi-v4 | 13 | -200.00 | -200.00 | -771.25 | 255 | 7.77 | 8.31 |
| Taxi-v4 | 29 | -200.00 | -200.00 | -737.83 | 266 | 7.95 | 8.46 |
| Taxi-v4 | 47 | -200.00 | -200.00 | -750.92 | 277 | 7.85 | 8.35 |
| LunarLander-v3 | 13 | -102.23 | -145.64 | -149.09 | 1721 | 7.15 | 7.68 |
| LunarLander-v3 | 29 | -155.93 | -106.28 | -141.67 | 1694 | 7.19 | 7.59 |
| LunarLander-v3 | 47 | -196.10 | -131.11 | -185.11 | 1351 | 7.24 | 7.67 |
| HalfCheetah-v5 | 13 | -0.62 | 0.02 | -275.93 | 110 | 9.15 | 11.49 |
| HalfCheetah-v5 | 29 | 0.17 | 0.12 | -291.57 | 118 | 9.71 | 11.97 |
| HalfCheetah-v5 | 47 | -0.02 | -0.52 | -277.37 | 114 | 9.12 | 11.36 |
| ALE/Pong-v5 | 13 | -21.00 | -21.00 | -20.33 | 46 | 24.97 | 35.06 |
| ALE/Pong-v5 | 29 | -21.00 | -21.00 | -20.17 | 46 | 18.47 | 28.24 |
| ALE/Pong-v5 | 47 | -21.00 | -21.00 | -20.33 | 46 | 18.63 | 28.82 |
| ALE/Breakout-v5 | 13 | 0.00 | 0.00 | 1.17 | 39 | 31.73 | 44.97 |
| ALE/Breakout-v5 | 29 | 0.00 | 0.00 | 1.25 | 34 | 24.29 | 37.42 |
| ALE/Breakout-v5 | 47 | 0.00 | 0.00 | 1.25 | 34 | 29.09 | 43.02 |

CartPole lag in allen drei Läufen über Zufall, die Höhe des Ergebnisses
schwankte aber stark. Acrobot erreichte in allen 36 Netzepisoden das
500-Schritte-Limit, ohne das Ziel zu erreichen. Taxi zeigt, warum Zufall
allein eine schwache Referenz sein kann: Das Netz erzielte durchgehend −200,
was bereits durch 200 Schritte ohne Zielbelohnung und ohne Strafaktionen
entstehen kann.

Pong blieb in allen drei Läufen unter dem gepaarten Zufallswert; alle
36 Holdout-Episoden der Netze endeten bei −21 Reward. Die drei
`auto_train()`-Phasen brauchten trotz sieben Sekunden nominellem
Trainingsbudget rund 18 bis 25 Sekunden. Das Budget deckt derzeit weder
die Profilierung noch die separat gemessenen Testepisoden ab. Auch Breakout
lag in allen drei Läufen unter Zufall; sämtliche Netze blieben auf den
Holdout-Episoden bei 0 Punkten.

Als Nächstes lohnt ein gepaarter A/B-Vergleich für Bildbeobachtungen,
beispielsweise repräsentativere Flächenmittelung statt einzelner
Pixelstichproben. Die getrennten Start-Seeds, das Trainingsbudget und der
Episodendeckel müssen dabei unverändert bleiben.

Die Messung ist ein Ausgangspunkt, kein Nachweis gelöster Umgebungen.
Kurze Zeitbudgets sind hardwareabhängig und erlauben keine Aussage über das
Ergebnis längerer Trainingsläufe. Die Anzahl der Fitnessaufrufe hilft, Laufzeit-
und Leistungsunterschiede bei späteren A/B-Vergleichen auseinanderzuhalten.
