# Personenstromanalyse mit YOLO26 und Multi-Object-Tracking

[中文](README.md) | [English](README_EN.md) | Deutsch

Ein Projekt zur Personenstromanalyse mit feststehender Kamera. Dies ist der V2-Standardbranch, nicht die ursprüngliche YOLOv8-Webcam-Demo für Schere, Stein, Papier. Dafür gibt es das [V1-Release](https://github.com/roclee2692/my_yoloV8/releases/tag/v1.0.0-rps-yolov8) (`v1.0.0-rps-yolov8`) und die [historischen Quellcodehinweise](legacy/rps_yolov8/README.md). V1-Daten, Gewichte und Ergebnisse befinden sich nicht im V2-Arbeitsbaum; ihre eigenen Lizenzbedingungen gelten weiterhin.

## Stand: V2 Phase 11

- Installierbares Python-Paket, strikte YAML-Konfiguration und CLI `people-flow`.
- Verifizierter Download von YOLOv8n-/YOLO26n-Gewichten, Personenfilter sowie ByteTrack/BoT-SORT. Track-IDs können fragmentieren oder wechseln; sie sind keine Personenidentitäten.
- Annotiertes MP4, Tracks pro Bild, effektive Konfiguration, Protokolle und Laufzeitmetriken.
- Gerichtete Überquerungen endlicher Zähllinien mit Mindestalter, Mindestbewegung, Sperrintervall und Regeln für kurze Track-Lücken; Ereignis-CSV und JPEG-Belegbilder.
- Belegung, Ein- und Austritte sowie Verweildauer in polygonalen ROIs. Nur tatsächlich beobachtete Fußpunkte zählen zur aktuellen Belegung.
- MOT17-Sequenz- und Ground-Truth-Validierung, MP4-Konvertierung mit vollständiger Bildzahlkontrolle sowie gemeinsame Zähl-/ROI-Algorithmen für GT und Vorhersagen. Fehlermetriken und IoU-basierte ID-Wechsel benötigen geeignete Labels.
- YAML-gesteuerte A/B/C-Modell-Tracker-Matrix mit Laufartefakten und `comparison.csv`.
- Evidenzbasierte Trainingsentscheidung (Phase 9), lokales Streamlit-Dashboard (Phase 10) und strukturierte Berichte (Phase 11).

## Installation

Laut [pyproject.toml](pyproject.toml) wird Python ≥ 3.10 benötigt; CI verwendet Python 3.11. Für die Erstinstallation und den Asset-Download ist ein Internetzugang erforderlich.

Linux/macOS bzw. Windows PowerShell:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,dashboard]"
```

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,dashboard]"
```

## Schnellstart und Ausgabe

Das Ultralytics-Beispielvideo wird heruntergeladen und liegt nicht im Git-Repository. Das Skript prüft die festgelegten Dateigrößen und SHA-256-Hashes. Vor der Demo ausführen:

```bash
people-flow validate-config --config configs/base.yaml
python scripts/download_phase3_assets.py
people-flow run --source data/samples/People-counting-compressed.mp4 --model yolo26n.pt --tracker bytetrack.yaml --classes 0 --device cpu --output-dir runs/demo
people-flow run --source data/samples/People-counting-compressed.mp4 --model yolo26n.pt --tracker bytetrack.yaml --classes 0 --device 0 --output-dir runs/counting_demo --counting-line 100 500 1100 500 --enter-side positive
people-flow run --source data/samples/People-counting-compressed.mp4 --model yolo26n.pt --tracker bytetrack.yaml --classes 0 --device 0 --output-dir runs/roi_demo --roi-name entrance_area --roi-point 100 100 --roi-point 1100 100 --roi-point 1100 650 --roi-point 100 650
```

Der erste Lauf nutzt die CPU; die folgenden Beispiele mit `--device 0` setzen CUDA voraus (gegebenenfalls `--device cpu` verwenden). Alternativ stehen `yolov8n.pt` und `botsort.yaml` zur Verfügung. Unbekannte Modellnamen werden nicht stillschweigend ersetzt; eigene Gewichte müssen vorhanden sein. Bestehende CLI-Ausgabeordner werden nur mit explizitem `--overwrite` überschrieben.

Die Linienrichtung definiert die positive und negative Seite. `--enter-side` tauscht Ein- und Austritt. Ein Track muss die endliche Linie tatsächlich überqueren und die konfigurierten Schwellen erfüllen. Eine ROI benötigt mindestens drei Eckpunkte; ihr Rand zählt als innen. Kurze Track-Lücken können dieselbe Verweildauer fortsetzen, zählen aber nicht zur beobachteten Belegung.

Die Ausgabe enthält `annotated.mp4`, `tracks.csv`, `run_config.yaml`, `runtime_metrics.json` und `run.log`. Zähllinien ergänzen `events.csv` und Belegbilder; ROIs ergänzen `occupancy.csv`, `dwell_times.csv` und `summary.json`.

## MOT17 und Auswertung

Den offiziellen Datensatz separat gemäß seinen Nutzungsbedingungen beziehen, nach `data/raw/MOT17/` entpacken und eine Sequenz konvertieren. Quelle und Verzeichnisstruktur stehen in der [Datenrichtlinie](data/README.md). Vor der Auswertung muss ein Inferenzlauf auf dem konvertierten Video die Datei `tracks.csv` erzeugen:

```bash
python scripts/prepare_mot17.py --root data/raw/MOT17 --split train
python scripts/mot_sequence_to_video.py --sequence data/raw/MOT17/train/MOT17-04-SDP --output data/interim/MOT17-04-SDP.mp4
people-flow run --source data/interim/MOT17-04-SDP.mp4 --model yolo26n.pt --tracker bytetrack.yaml --classes 0 --device cpu --output-dir runs/MOT17-04-SDP
python scripts/evaluate_experiment.py --mot-sequence data/raw/MOT17/train/MOT17-04-SDP --predicted-tracks runs/MOT17-04-SDP/tracks.csv --output-dir runs/MOT17-04-SDP/evaluation --counting-line 100 500 1100 500 --roi-point 100 100 --roi-point 1100 100 --roi-point 1100 650 --roi-point 100 650
```

Ground Truth und Vorhersagen nutzen dieselben Algorithmen für Ereignisse und ROIs; auf Fußgängerannotationen werden definierte Filter angewendet. Ohne GT bleiben Fehlermetriken nicht verfügbar; `count_mape` ist bei einem GT-Nenner von null ebenfalls null. Siehe [Phase 7](docs/architecture/PHASE7_GROUND_TRUTH_EVALUATION.md).

## Historische Baseline und Trainingsentscheidung (Phasen 8–9)

Der dokumentierte A/B/C-Versuch mit einer RTX 4060 Laptop GPU nutzte ein prüfsummengeprüftes, **heruntergeladenes** Ultralytics-Beispiel ohne annotierte Ground Truth. GT-abhängige Fehler und ID-Wechsel sind daher als JSON-`null` (nicht verfügbar) dokumentiert, nicht als Zahl 0. Der einzelne sequenzielle Versuch enthält einen Kaltstart und verwendete Ultralytics 8.4.37 statt der aktuell festgelegten 8.4.114. Er belegt weder eine Genauigkeitsrangfolge noch einen allgemeinen Geschwindigkeitsvorteil. Siehe [Versuchsmatrix](docs/architecture/PHASE8_EXPERIMENT_MATRIX.md) und [Baseline-Ergebnisse](docs/experiments/BASELINE_RESULTS.md).

Mit heruntergeladenen Eingaben und geeigneter CUDA-Umgebung:

```bash
python scripts/run_baseline.py --config configs/experiments/baseline.yaml --project-root .
python scripts/assess_training_readiness.py --comparison runs/experiments/comparison.csv --output runs/training/phase9_readiness.json
```

Die dokumentierte Trainingsentscheidung lautet `deferred`, `training_allowed: false`. Aus dem unbeschrifteten Beispiel folgt kein Trainings- oder Genauigkeitsergebnis. Siehe [Phase 9](docs/experiments/PHASE9_TRAINING_DECISION.md).

## Dashboard und Berichte (Phasen 10–11)

```bash
python -m streamlit run dashboard/app.py
people-flow report --run-dir runs/experiments/C_yolo26n_botsort --provider deterministic
```

Das lokale Dashboard unter `http://localhost:8501` unterstützt Videoeingabe, Geometriekonfiguration, Fortschrittsanzeige, Visualisierung und Artefakt-Downloads. Fehlende Ground Truth wird angezeigt. Die verfügbaren Geräte hängen von Python/Torch ab. Ohne Überschreiben erhalten doppelte Dashboard-Lauf-IDs ein neues Verzeichnis mit Suffix. Siehe [Phase 10](docs/architecture/PHASE10_DASHBOARD.md).

Der Bericht verarbeitet ausschließlich `summary.json`, `runtime_metrics.json` und `evaluation.json` und schreibt `report.md` und `report_metadata.json`. Der deterministische Provider vermerkt `llm_used: false`. Ein ausdrücklich konfigurierter OpenAI-kompatibler Endpunkt kann geprüften Text ohne Ziffern liefern; exakte Zahlen stammen aus validierten JSON-Daten. Aussagen im Fließtext müssen dennoch geprüft werden. Die historische Validierung nutzte den deterministischen Provider; der externe Adapter wurde mit Mocks, nicht mit einem Live-LLM geprüft. Siehe [Phase 11](docs/architecture/PHASE11_LLM_REPORT.md).

## Qualitätsprüfung

```bash
ruff check .
pytest -q
python -m mypy src tests scripts
```

Der [CI-Lauf der V2-Revision vor der Dokumentationsprüfung](https://github.com/roclee2692/my_yoloV8/actions/runs/31258265238) war erfolgreich. CI führt Ruff, pytest und mypy für `src tests` aus; der obige lokale Befehl prüft zusätzlich scripts. CI verwendet synthetische/kleine Tests ohne GPU, Modellgewichte oder offiziellen Beispieldownload. Dies ist keine Genauigkeitsmessung mit annotierten Daten.

## Daten und Lizenz

Quelldatensätze, Eingabevideos und Gewichte liegen außerhalb des V2-Arbeitsbaums; generierte Ergebnisse werden lokal unter `runs/` gespeichert. Das Projekt behält die [MIT-Lizenz](LICENSE); diese ersetzt weder Daten- noch Abhängigkeits- oder Modelllizenzen. Für Ultralytics gelten die jeweils einschlägigen AGPL-3.0- oder Enterprise-Bedingungen. Siehe [offizielle Ultralytics-Lizenz](https://www.ultralytics.com/license), [Datenrichtlinie](data/README.md) und [V1-Audit](docs/audit/V1_REPOSITORY_AUDIT.md). Nur autorisierte Videos verarbeiten, Zugriff auf identifizierbare Aufnahmen und Ergebnisse begrenzen und das Projekt nicht zur Identitätserkennung einsetzen.
