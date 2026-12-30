# YANE Benchmarks

Langzeittests zur Verifikation der Evolutionslogik. Dienen als Referenz bei
zukünftigen Änderungen, um Regressionen und Verbesserungen zu erkennen.

## Dateistruktur

`YYYY-MM-DD_<umgebung>[_notiz].md` — ein File pro Testsession.

## Skripte

```bash
python -m yane.benchmarks.run_suite --fast
python -m yane.benchmarks.long_examples --max-minutes 30 --solved-repeats 10
python -m yane.benchmarks.long_examples --parallel auto --max-cpu-percent 85 --pause-cpu-percent 95 --min-free-gb 3
python -m yane.benchmarks.forward_bench --sizes 10 50 200 1000
python -m yane.benchmarks.compare_lamarck_modes --env Acrobot-v1 --modes hc nes sa cma_es
python -m yane.benchmarks.descriptor_weight_ablation --max-iter 1000 --seeds 3
python -m yane.benchmarks.meta_policy_ablation --max-iter 1000 --seeds 3
python -m yane.benchmarks.cppn_indirect_ablation --max-iter 1000 --seeds 3
```

- `run_suite.py`: Standard-Suite über mehrere Seeds.
- `long_examples.py`: Langtest-Harness für alle GUI-Beispiele. Standard ist
  sequenziell; mit `--parallel N` oder `--parallel auto` laufen mehrere Beispiele
  in eigenen Prozessen. Der Scheduler startet neue Jobs nur bei CPU-/RAM-Headroom
  (`--max-cpu-percent`, `--min-free-gb`), pausiert Worker oberhalb von
  `--pause-cpu-percent`, setzt sie unter `--resume-cpu-percent` fort und schreibt
  pro Beispiel ein Teilresultat.
- `forward_bench.py`: Microbenchmarks für `forward()`.
- `compare_lamarck_modes.py`: Vergleich von Hill-Climbing, NES, SA und CMA-ES auf
  Acrobot/LunarLander.
- `descriptor_weight_ablation.py`: Vergleich von Task-only, festen und adaptiven
  Descriptor-/Fitness-Komponenten auf XOR.
- `meta_policy_ablation.py`: Vergleich von festen, handadaptiven und evolvierten
  Policy-Parametern auf XOR.
- `cppn_indirect_ablation.py`: Vergleich von direkter Kodierung und
  CPPN-generierten HyperNEAT-Substraten auf XOR.

## Standardkonfiguration (sofern nicht anders angegeben)

| Parameter | Wert |
|---|---|
| Pop-Größe | 150 |
| n\_eval | 3 (mean) |
| Laufzeit | 30 Min |
| Branch | major-update |

## Laufende Ergebnisse (Kurzübersicht)

| Datum | Umgebung | Dauer | Gelöst | Best Fitness | Commit |
|---|---|---|---|---|---|
| 2026-05-19 | CartPole-v1 | 1 Min | Ja (Iter ~2300) | 500.0 | vor benchmarks |
| 2026-05-19 | Taxi-v4 | 1 Min | Nein | -147.5 | vor benchmarks |
| 2026-05-19 | Acrobot-v1 | 30 Min | Ja (Iter 3269) | 11.804 | c7bef0d |
| 2026-05-19 | MountainCar Cont. | 3 Min | Ja (Iter 3907) | 10.514 | c7bef0d |
| 2026-05-19 | MountainCar Cont. | 30 Min | Ja (Iter 7255) | 10.514 | c7bef0d |
| 2026-05-19 | LunarLander-v3 | 30 Min | Nein | 135.54 | c7bef0d |
| 2026-05-19 | BipedalWalker-v3 | 30 Min | Ja (Iter ~4551, ~16 Min) | 4.67 | 515ca96 |
| 2026-05-21 | Blackjack-v1 | 3 Min | Nein | −0.0880 | 3ed1b0f |

## Headless Automodus: Gymnasium und Atari

`auto_gym.py` ruft den regulären `auto_train()`-Pfad auf, nicht die
aufgabenspezifischen GUI-Presets. Eingabe- und Aktionsgröße werden aus den
Gymnasium-Spaces abgeleitet. Unterstützt sind flach darstellbare Beobachtungen
(einschließlich verkleinerter Bilder), diskrete Aktionen und begrenzte
kontinuierliche Aktionen. Für `ALE/` muss zusätzlich `ale-py` installiert sein.

```bash
python -m yane.benchmarks.auto_gym CartPole-v1 ALE/Pong-v5 --seeds 0 1 2 --train-seconds 10 --holdouts 5
```

Der Bericht enthält pro Lauf das Budget, die Paketversionen, das rohe
Trainingsreward und die Rewards des besten gefundenen Netzes und eines
Zufallsagenten auf denselben, vom Training getrennten Start-Seeds.
`fitness_calls` zählt alle Aufrufe der Bewertungsfunktion durch
`auto_train()`, einschließlich Profilierung und Training, aber ohne
Holdout- oder Zufallsepisoden. `auto_seconds` misst die gesamte
`auto_train()`-Phase und schließt die Holdout-Tests ebenfalls aus.
Ein Referenzlauf über sieben Umgebungen ist im
[Automodus-Baselinebericht](2026-12-04_auto_gym_baseline.md) dokumentiert. Eine
Verbesserung gegenüber Zufall ist kein Nachweis, dass eine Umgebung gelöst ist.
Die Zeitgrenze gilt für die Trainingsschleife; Profilierung und Holdout-Tests
kommen hinzu. Fehler pro Fall erscheinen als JSON und ergeben einen
Exitcode ungleich null, ohne die restlichen Fälle zu überspringen.

Für einen Vergleich der Bildvorverarbeitung gibt es `--pixel-sampling center`
(Standard, ein Bildpunkt je Zelle) und `--pixel-sampling area` (Mittelwert
aller Bildpunkte der Zelle). Beide verwenden dieselbe Eingabedimension. Das
ist eine Benchmark-Option; der reguläre Trainingsalgorithmus und die GUI
werden nicht geändert. Vergleiche bei gleichem Zeitbudget auch
`fitness_calls`: Die Bildvorverarbeitung kann unterschiedlich teuer sein.

Für diskrete Aktionen kann `--trace-actions` zusätzlich pro Episode
Aktionshäufigkeiten, Wechsel, Gleichstände und positive/negative
Belohnungsschritte protokollieren (Profilierung, Training, Holdouts und
Zufall getrennt). `--exploration-rate 0.1` ersetzt versuchsweise 10 % der
Netzaktionen durch Zufallsaktionen, `--sample-ties` löst exakte
Gleichstände unter den besten Aktionen zufällig statt nach erstem Index.
Beide Optionen sind beim Training und bei der Auswertung aktiv; sie
verändern weder die zufällige Vergleichspolitik noch die Standardwerte.
Der [Explorationsvergleich](2026-12-07_discrete_exploration.md)
dokumentiert den Nutzen und die Grenzen der Versuche.

### Vergleich mit festem Bewertungsbudget (experimentell)

```bash
python -m yane.benchmarks.auto_gym CartPole-v1 ALE/Pong-v5 --seeds 0 1 2 --train-evaluations 100 --warmup 5 --holdouts 5
```

Statt eines Zeitbudgets kann der Benchmark die tatsächlichen skalaren
Aufrufe der Bewertungsfunktion in der Trainingsschleife begrenzen.
Optionale Gewichtsverfeinerung wird vor ihrer Ausführung so reduziert,
dass Platz für eine vollständige Hauptbewertung (sowie möglichst die
konfigurierten Anytime-Promotionen) bleibt. Kein Kandidat wird mitten
in einer Gewichtsänderung abgebrochen, nur um das Budget aufzufüllen.
Die Standardtrainings-API und die GUI bleiben unverändert.

`training_calls` und `profiling_calls` werden unabhängig gezählt;
ihre Summe ergibt `fitness_calls`. Ein früherer regulärer Stopp kann
das Budget unterschreiten. Vergleiche nur tatsächlich gleiche
Trainings- und Profilierungszahlen. Die Grenze zählt Bewerteraufrufe,
nicht simulierte Schritte, Laufzeit oder bereits erfolgte Holdouts.
Bei Gymnasium ist ein Bewerteraufruf eine Episode mit dem eingestellten
Schrittelimit; tatsächlich ausgeführte Episodenschritte können variieren.
Der experimentelle Modus unterstützt skalare Einzelbewertungen und
Anytime-Evaluation mit Mindestanzahl eins. Andere Evaluierungsformen
werden abgelehnt, statt unvollständig bewertete Kandidaten einzureichen.
`--train-seconds` ist alternativ, nicht gleichzeitig verwendbar.
Bei umfangreichen Läufen zusätzlich eine externe Laufzeitgrenze setzen.

### Abhängigkeit von Beobachtungen messen (opt-in)

```bash
python -m yane.benchmarks.auto_gym CartPole-v1 Pendulum-v1 ALE/Pong-v5 --seeds 103 107 109 --train-evaluations 100 --warmup 5 --holdouts 6 --observation-ablation
```

Die Zusatzdiagnose verwendet das bereits trainierte Netz auf denselben
Holdout-Seeds (kein zusätzliches Training, keine zufällige Exploration,
keine zufällige Auflösung von Gleichständen, kein probabilistisches
Ausgaberauschen). Für jede Episode werden frische Netzkopien zurückgesetzt.
Ein Netz bekommt laufend echte Beobachtungen, ein anderes nur die kodierte
Startbeobachtung. Ein drittes Netz läuft als Schatten auf der Live-Trajektorie;
seine abweichenden Entscheidungen werden gezählt, aber nicht ausgeführt.
Auch kontinuierliche Aktionen werden unterstützt (absolute Toleranz 1e-6).
Netzzustand darf sich weiterhin über die Zeit entwickeln.

`observation_ablation` meldet die beiden Greedy-Rewards, ihre Differenz,
Aktionsabweichungen auf gleicher Trajektorie und Episodenschritte getrennt.
Bei Atari wird auch die Sticky-Action-Wahrscheinlichkeit protokolliert.
`episode_steps` zählt zusätzlich die tatsächlichen Schritte der bisherigen
Profilierungs-, Trainings-, Holdout- und Zufallsdurchläufe. Diagnoseschritte
werden nur in deren eigenen Feldern gezählt; die Aufrufbudgets bleiben
unverändert. Mehr Aktionsabweichungen allein belegen keine Verbesserung:
erst ein konsistenter unabhängiger Reward-Vorteil mit echten Beobachtungen
spricht für deren Nutzen. Recurrent Policies können auch ohne wechselnde
Eingabe verschiedene Aktionen erzeugen. Unterschiedliche Episodenlängen
und Zufall der Umgebung müssen bei der Interpretation berücksichtigt werden.

### Tatsächliche Profiling-Eingaben zusammenfassen (opt-in)

```bash
python -m yane.benchmarks.auto_gym CartPole-v1 ALE/SpaceInvaders-v5 --seeds 113 --train-evaluations 17 --warmup 5 --profile-observations
```

`--profile-observations` erfasst während der ohnehin ausgeführten
Warmup-Evaluierungen bis zu zehn numerische Eingabevektoren pro Profiling-Lauf
(maximal 4096 Eingaben je Vektor; größere Breiten werden nicht gespeichert).
Die JSON-Ausgabe enthält nur die Anzahl beobachteter Zeilen, gültiger und
unterschiedlicher Stichproben sowie in der Stichprobe variierender Dimensionen,
keine Rohwerte. Das ist eine Diagnose, keine Änderung der Fitnessfunktion,
Trainingsstrategie oder effektiven Eingabedimension. Auch Evaluatoren außerhalb
von Gym können `profile_problem(..., capture_observations=True)` verwenden.
Nur Aufrufe von `forward`/`forward_batch` am direkt übergebenen Warmup-Genom
im aktuellen Evaluator-Kontext werden erfasst; Kopien und andere Modelle sowie
Holdouts zählen nicht. Zeitmessungen können durch die optionale Erfassung
beeinflusst werden.
