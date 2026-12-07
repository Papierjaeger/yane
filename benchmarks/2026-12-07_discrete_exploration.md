# Diskrete Exploration im Automodus: Pong, Breakout und CartPole

Beim [vorherigen Pixelvergleich](2026-12-07_atari_pixel_ab.md) lagen
beide Bildvarianten auf allen Holdouts unter Zufall. Hier messen wir,
welche Aktionen tatsächlich ausgeführt werden und ob die Netze jemals
eine **positive Einzelbelohnung** erhalten. Eine positive Einzelbelohnung
ist nicht gleichbedeutend mit einem positiven Episodenergebnis.

## Versuchsaufbau

- Basis: `e54dfdde730ad7e279766be504087903bd0e99df` plus Benchmark-Tracing;
  Gymnasium 1.4.0, ALE-py 0.12.1, NumPy 2.5.5.
- Pro Umgebung (Pong, Breakout und CartPole als Nicht-Atari-Kontrolle)
  drei Trainingsseeds: 13, 29, 47. Pro Variante und Seed identischer
  Startseed im Training, zwölf identische getrennte Holdout-Seeds und
  dieselbe Zufallspolitik auf diesen Holdouts. Alle Atari-Bilder wie
  vorher als Graustufen mit Mittelpunktabtastung.
- Je 7 s nominelles Trainingsbudget, Warmup 12 (jedes Netz zweimal),
  Deckel 1.600 Gym-Schritte; tatsächliche Auswertungszahl und
  `auto_train()`-Zeit separat. Reihenfolge 0% zuerst bei 13 und 47,
  10% zuerst bei 29. Zusätzlich die Atari-Runde mit ausschließlich
  zufälliger Auswahl zwischen exakt gleich bewerteten besten Aktionen
  im Anschluss; dieser Zusatzvergleich ist explorativ.
- Bei 10% werden Aktionsvorschläge in Training **und** Holdout mit
  Seed-basiertem Zufall überschrieben. Ein höherer Holdout-Score zeigt
  deshalb nicht isoliert Lernfortschritt: Auch die zufälligen
  Testaktionen selbst können ihn erhöhen. Bei Gleichstand wird nur
  unter den gleich bewerteten besten Aktionen gewählt.
- Gezählt werden Auswertungen, nicht unabhängige Netze oder
  unterschiedliche Starts: Warmup wiederholt dieselben 12 Netze
  und dieselbe Trainingsumgebung. Die niedrigen Budgets können
  spätere Lernfortschritte nicht ausschließen.

Vom Verzeichnis oberhalb des Checkouts:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for env in ALE/Pong-v5 ALE/Breakout-v5 CartPole-v1; do
  for seed in 13 29 47; do
    rates=(0 0.1)
    if [[ "$seed" == 29 ]]; then rates=(0.1 0); fi
    for rate in "${rates[@]}"; do
      cap=60
      [[ "$env" == ALE/* ]] || cap=20
      timeout --kill-after=3s "${cap}s" python -m yane.benchmarks.auto_gym "$env" \
        --seeds "$seed" --train-seconds 7 --max-steps 1600 --holdouts 12 \
        --warmup 12 --trace-actions --exploration-rate "$rate"
    done
  done
done
for env in ALE/Pong-v5 ALE/Breakout-v5; do
  for seed in 13 29 47; do
    timeout --kill-after=3s 64s python -m yane.benchmarks.auto_gym "$env" \
      --seeds "$seed" --train-seconds 7 --max-steps 1600 --holdouts 12 \
      --warmup 12 --trace-actions --sample-ties
  done
done
```

Die feste Vergleichspolitik wählt die beste feste Vorzugsaktion ausschließlich
auf dem Trainingsseed. Danach wird nichts mehr angepasst. Netz und feste
Politik erhalten dieselbe 10-prozentige Zufallsregel. Ausführen mit
`python -m yane.benchmarks.fixed_exploration_control`.

## Belohnungen und Aktionsvielfalt

Der Holdout-Wert ist der mittlere Raw Reward auf den zwölf Testepisoden.
„Eine Aktion“ zählt Episoden, in denen immer dieselbe Aktion ausgewählt
wurde, nicht die Anzahl der Agenten, die sich über mehrere Episoden
gleich verhielten.

| Umgebung | Seed | Train (0/10%) | Holdout 0% | Holdout 10% | Zufall | Fitness-Aufrufe | Auto s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ALE/Pong-v5 | 13 | -21.00/-20.00 | -21.00 | -20.67 | -20.33 | 46/46 | 18.0/21.5 |
| ALE/Pong-v5 | 29 | -21.00/-21.00 | -21.00 | -20.67 | -20.17 | 46/46 | 18.3/17.2 |
| ALE/Pong-v5 | 47 | -21.00/-18.00 | -21.00 | -20.92 | -20.33 | 46/46 | 18.6/23.2 |
| ALE/Breakout-v5 | 13 | 0.00/7.00 | 0.00 | 6.75 | 1.17 | 39/44 | 29.0/17.8 |
| ALE/Breakout-v5 | 29 | 0.00/2.00 | 0.00 | 0.83 | 1.25 | 34/54 | 27.5/14.2 |
| ALE/Breakout-v5 | 47 | 0.00/2.00 | 0.00 | 1.75 | 1.25 | 34/49 | 30.0/14.9 |
| CartPole-v1 | 13 | 91.00/44.00 | 41.17 | 29.17 | 23.00 | 5014/5339 | 7.1/7.1 |
| CartPole-v1 | 29 | 175.00/301.00 | 25.08 | 176.83 | 23.08 | 5773/3559 | 7.1/7.0 |
| CartPole-v1 | 47 | 158.00/146.00 | 197.67 | 195.50 | 32.00 | 6914/5284 | 7.1/7.0 |

| Umgebung | Zufallsaktionen | Phase | Episoden | Eine Aktion | Mind. 1 Pluspunkt-Schritt | Median Aktionen/Episode | Verschiedene Returns je Seed |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| ALE/Pong-v5 | 0% | profiling | 72 | 70 | 0 | 1 | 1/1/1 |
| ALE/Pong-v5 | 0% | training | 66 | 66 | 0 | 1 | 1/1/1 |
| ALE/Pong-v5 | 0% | heldout | 36 | 36 | 0 | 1 | 1/1/1 |
| ALE/Pong-v5 | 0% | random | 36 | 0 | 19 | 6 | 3/3/3 |
| ALE/Pong-v5 | 10% | profiling | 72 | 0 | 14 | 6 | 2/1/2 |
| ALE/Pong-v5 | 10% | training | 66 | 0 | 34 | 6 | 2/1/2 |
| ALE/Pong-v5 | 10% | heldout | 36 | 0 | 8 | 6 | 2/3/2 |
| ALE/Pong-v5 | 10% | random | 36 | 0 | 19 | 6 | 3/3/3 |
| ALE/Breakout-v5 | 0% | profiling | 72 | 72 | 0 | 1 | 1/1/1 |
| ALE/Breakout-v5 | 0% | training | 35 | 35 | 0 | 1 | 1/1/1 |
| ALE/Breakout-v5 | 0% | heldout | 36 | 36 | 0 | 1 | 1/1/1 |
| ALE/Breakout-v5 | 0% | random | 36 | 0 | 22 | 4 | 4/4/4 |
| ALE/Breakout-v5 | 10% | profiling | 72 | 0 | 16 | 4 | 2/3/3 |
| ALE/Breakout-v5 | 10% | training | 75 | 0 | 56 | 4 | 2/2/2 |
| ALE/Breakout-v5 | 10% | heldout | 36 | 0 | 27 | 4 | 4/3/3 |
| ALE/Breakout-v5 | 10% | random | 36 | 0 | 22 | 4 | 4/4/4 |
| CartPole-v1 | 0% | profiling | 72 | 64 | 72 | 1 | 5/2/3 |
| CartPole-v1 | 0% | training | 17629 | 15272 | 17629 | 1 | 58/56/31 |
| CartPole-v1 | 0% | heldout | 36 | 1 | 36 | 2 | 10/11/11 |
| CartPole-v1 | 0% | random | 36 | 0 | 36 | 2 | 11/8/11 |
| CartPole-v1 | 10% | profiling | 72 | 38 | 72 | 1 | 5/1/3 |
| CartPole-v1 | 10% | training | 14110 | 2355 | 14110 | 2 | 20/71/30 |
| CartPole-v1 | 10% | heldout | 36 | 0 | 36 | 2 | 7/11/10 |
| CartPole-v1 | 10% | random | 36 | 0 | 36 | 2 | 11/8/11 |

## Zusatzkontrollen: feste Aktion und exakte Gleichstände

| Umgebung | Seed | Train (feste Aktion / Gleichstand) | Holdout feste Aktion + 10% | Holdout Gleichstand | Zufall | Gleichstand Aufrufe / Auto s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ALE/Pong-v5 | 13 | -20.00 / -21.00 | -20.67 | -20.17 | -20.33 | 46 / 21.6 |
| ALE/Pong-v5 | 29 | -21.00 / -21.00 | -20.67 | -20.42 | -20.17 | 46 / 19.2 |
| ALE/Pong-v5 | 47 | -18.00 / -21.00 | -20.92 | -20.33 | -20.33 | 46 / 24.3 |
| ALE/Breakout-v5 | 13 | 7.00 / 0.00 | 6.75 | 1.08 | 1.17 | 39 / 15.5 |
| ALE/Breakout-v5 | 29 | 4.00 / 1.00 | 6.58 | 1.50 | 1.25 | 39 / 20.0 |
| ALE/Breakout-v5 | 47 | 3.00 / 0.00 | 6.08 | 0.75 | 1.25 | 34 / 14.2 |
| CartPole-v1 | 13 | 12.00 / – | 9.50 | – | 23.00 | – |
| CartPole-v1 | 29 | 10.00 / – | 10.00 | – | 23.08 | – |
| CartPole-v1 | 47 | 12.00 / – | 10.08 | – | 32.00 | – |

## Ergebnis und nächste Entscheidung

- **Greedy-Start bei Atari:** Pong verwendete in 70/72 Profiling-Auswertungen
  nur eine Aktion, Breakout in 72/72. Kein einziger dieser 144
  Profiling-Episoden hatte eine positive Einzelbelohnung; pro
  Trainingsseed gab es genau einen beobachteten Return. In beiden
  Spielen wiederholten die ausgewählten Greedy-Netze auch in allen
  36 Holdout-Episoden jeweils nur eine Aktion. Das ist eine Diagnose
  für diese kurzen Läufe, keine Aussage über jedes Atari-Spiel.
- **10 % Zufall bringt Signal, aber keinen Beleg fürs Lernen:** In
  Breakout stieg der mittlere Raw Reward von 0 auf 3,11; die feste
  Aktion mit demselben Zufallsanteil erreichte 6,47 und war in jedem
  Paar mindestens gleich gut. In Pong reproduzierte die feste Politik
  sogar jeden einzelnen Holdout-Reward des Netzes mit Zufallsaktionen.
  Der komplett zufällige Agent blieb in Pong im Mittel jedes Seeds
  besser als das Netz mit 10 % Zufallsaktionen.
- **Zufällige Auflösung exakter Gleichstände** brachte gegenüber
  gewöhnlichem Zufall keinen konsistenten Vorteil. In allen sechs
  Atari-Holdout-Gruppen waren in jedem Schritt mindestens zwei
  Ausgaben exakt gemeinsam maximal. Die auswählbaren Aktionen können
  dennoch eine Teilmenge aller Aktionen sein.
- **CartPole ist eine Gegenprobe:** Das Netz übertraf die feste Aktion
  mit Zufallsanteil auf allen drei Seeds deutlich. Gegen Greedy war
  der Effekt von 10 % Zufall gemischt (ein besserer Seed, zwei schlechtere).
  Ein fester Zufallsanteil wird daher nicht zum Standard.
- **Als Nächstes:** Eine Initialisierung testen, die bei wechselnden
  Beobachtungen eingangsabhängige Aktionsausgaben erzeugt, statt um
  jede Aktion nur Zufall zu legen. Fairerweise zuerst den Anteil
  beobachtungsabhängiger Entscheidungen im Profiling messen. Danach
  Zeit- und Auswertungsbudget sowie ausgeschlossene Testseeds messen
  und sowohl gegen Zufall als auch gegen die beste feste trainierte
  Aktion mit vergleichbarer Zufallsregel testen. Nichts pro Spiel fest
  kodieren und keinen Default allein anhand von mehr Pluspunkten im
  Warmup umstellen.
