# Self-Healing Selenium Framework

Ein intelligentes Test-Automatisierungs-Framework, das **Selenium-Locator-Fehler automatisch repariert**, indem es DOM-Element-Merkmale analysiert, mehrdimensionale Ähnlichkeitsvergleiche durchführt und mit einem Machine-Learning-Klassifikator die besten Kandidaten identifiziert.

---

## Problemstellung

UI-Tests brechen häufig, wenn sich Element-Attribute wie `id`, `class` oder Position im DOM ändern — obwohl das Element funktional noch existiert. Dieses Framework erkennt solche Änderungen automatisch und findet das richtige Element trotzdem.

## Architektur

```
┌──────────────────────────────────────────────────────────────┐
│                    SelfHealingDriver                         │
│              (Selenium-WebDriver-Wrapper)                    │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│   find_element()                                             │
│        │                                                     │
│        ├── Erfolg → Element im Cache speichern               │
│        │                                                     │
│        └── NoSuchElementException                            │
│                 │                                            │
│                 ▼                                            │
│        ┌───────────────────┐                                 │
│        │ SelfHealingEngine │                                 │
│        └────────┬──────────┘                                 │
│                 │                                            │
│    ┌────────────┼────────────────┐                           │
│    ▼            ▼                ▼                           │
│ Feature     Similarity       ML Classifier                   │
│ Extractor   Engine           (RandomForest /                 │
│             (Levenshtein,     LogisticRegression)            │
│              Jaccard)                                        │
│                 │                                            │
│                 ▼                                            │
│        ConfidenceDecisionEngine                              │
│        ├── ≥ 85% → AUTO_HEAL                                 │
│        ├── ≥ 50% → REVIEW                                    │
│        └── < 50% → FAIL                                      │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

## Komponenten

| Modul | Beschreibung |
|---|---|
| **`selenium_wrapper.py`** | `SelfHealingDriver` — Drop-in Wrapper um den Selenium WebDriver. Fängt `NoSuchElementException` ab und startet die Healing-Pipeline. |
| **`self_healing_engine.py`** | Orchestriert den gesamten Heilungsprozess: Kandidatensuche → Feature-Extraktion → Ähnlichkeitsberechnung → ML-Vorhersage → Entscheidung. |
| **`feature_extractor.py`** | Extrahiert strukturierte DOM-Merkmale (Tag, ID, Klassen, Text, XPath, Position, Parent-Tag) aus Selenium WebElements. |
| **`similarity_engine.py`** | Berechnet mehrdimensionale Ähnlichkeit über Levenshtein-Distanz (ID, Text), Jaccard-Index (CSS-Klassen) und Positionsabweichung. |
| **`ml_classifier.py`** | Random Forest / Logistic Regression Klassifikator, der aus Similarity-Scores eine Match-Wahrscheinlichkeit ableitet. |
| **`decision_engine.py`** | Schwellenwert-basierte Entscheidungslogik: Auto-Heal, Review oder Fail. |
| **`element_cache.py`** | Persistiert Element-Fingerprints als JSON auf der Festplatte, damit sie zwischen Testläufen erhalten bleiben. |
| **`training.py`** | Erzeugt synthetische Trainingsdaten und trainiert das ML-Modell. |

## Voraussetzungen

- **Python** ≥ 3.10
- **Google Chrome** + passender [ChromeDriver](https://chromedriver.chromium.org/)

## Installation

Alle Befehle werden im Repository-Root ausgeführt (dem Ordner, der `self_healing/` enthält),
weil das Paket über `python -m self_healing.<modul>` gestartet wird.

```bash
# Repository klonen
git clone https://github.com/Okan-HsAalen/SE-Projekt.git
cd SE-Projekt

# Virtuelle Umgebung anlegen und aktivieren (macOS/Linux)
python3 -m venv .venv
source .venv/bin/activate

# Abhängigkeiten installieren
pip install -r self_healing/requirements.txt
```

Den passenden ChromeDriver lädt Selenium (≥ 4.6) beim ersten Start automatisch herunter;
installiert sein muss nur Google Chrome.

### Abhängigkeiten

- `selenium` ≥ 4.0.0
- `scikit-learn` ≥ 1.3.0
- `numpy` ≥ 1.24.0
- `python-Levenshtein` ≥ 0.21.0

## Schnellstart

### 1. Modell trainieren

```bash
python -m self_healing.training
```

Erzeugt 2.000 synthetische Trainingsbeispiele und speichert das trainierte Modell als `self_healing_model.pkl`.

### 2. Self-Healing Driver verwenden

```python
from selenium import webdriver
from selenium.webdriver.common.by import By
from self_healing.selenium_wrapper import SelfHealingDriver

# Normalen WebDriver erstellen
raw_driver = webdriver.Chrome()

# Mit Self-Healing wrappen
driver = SelfHealingDriver.create(raw_driver)

# Ab hier wie gewohnt verwenden
driver.get("https://example.com")
element = driver.find_element(By.ID, "submit-btn")
element.click()

driver.quit()
```

Wenn sich `submit-btn` zu `order-submit` ändert, erkennt das Framework den ursprünglichen Button anhand seiner Merkmale und repariert den Locator automatisch.

### 3. Demo ausführen

```bash
python -m self_healing.example_test
```

Die Demo zeigt den vollständigen Healing-Prozess: Elemente werden auf einer initialen Seite registriert, die Seite wird modifiziert (geänderte IDs und Klassen), und das Framework findet die Elemente trotzdem.

### 4. Vollständige Testsuite ausführen (`my_test.py`)

```bash
python -m self_healing.my_test
```

Führt **14 automatisierte Tests** gegen die mitgelieferte Website (`website/index.html`) aus — aufgeteilt in funktionale und visuelle UI-Tests:

**Funktionale Tests:**
| Test | Prüft |
|---|---|
| Navigation | Markenname, aktive Links, Sidebar-Navigation |
| Search Bar | Texteingabe im Suchfeld |
| Hero Section | Titel, Untertitel, Call-to-Action-Button |
| Stat Cards | Statistik-Kacheln (User, Revenue, Orders, Rating) |
| Form | Eingabefelder, Dropdowns, Checkbox, Submit/Reset-Buttons |
| Activity Table | Tabelleneinträge, Status-Badges, Export-Button |
| Footer | Copyright-Jahr, Privacy/Imprint/Contact-Links |

**UI / CSS Visual Tests:**
| Test | Prüft |
|---|---|
| UI Navbar | Hintergrundfarbe, Höhe, Sichtbarkeit |
| UI Hero | Schriftgröße, Schriftgewicht |
| UI Buttons | Button-Farbe, Border-Radius, Dimensionen |
| UI Stat Cards | Kartenfarbe, Border-Radius, Schriftgröße |
| UI Form | Input-Hintergrund, Textfarbe, Border-Radius |
| UI Table | Badge-Farben (Success/Warning), Sichtbarkeit |
| UI Footer | Sichtbarkeit, Textfarbe |

Die Ergebnisse werden in drei Kategorien ausgegeben: **passed**, **review** (kleine Abweichung, manuelle Prüfung nötig) und **failed**.

### 5. Self-Healing an der Website zeigen

1. `python -m self_healing.my_test` mit der unveränderten `website/index.html` ausführen. Dabei
   werden die aktuellen Fingerprints aller Elemente im Cache gespeichert. Das gilt auch nach
   `example_test`, das den Eintrag `id=submit-btn` mit seiner eigenen Demo-Seite überschreibt.
2. Den Save-Button in `website/index.html` nach einem der Szenarien aus dem Kommentar darunter ändern:

   | Änderung | Erwartete Entscheidung |
   |---|---|
   | `id="save-btn"` (nur die ID ändert sich) | `AUTO_HEAL` |
   | `id="confirm-save"` und Text `Save and submit` | `REVIEW` (Element wird gefunden; der Form-Test scheitert danach an seiner Text-Assertion `== "Save"`) |
   | Button durch `<div id="xyz-99" class="wrapper container">Confirm and proceed</div>` ersetzen | `FAIL` |

3. `python -m self_healing.my_test` erneut ausführen. Das Log zeigt die Healing-Entscheidung mit Konfidenz.
4. Die Änderung wieder zurücknehmen.

## Ähnlichkeitsberechnung

Die Similarity Engine kombiniert vier gewichtete Metriken:

| Metrik | Gewicht | Verfahren |
|---|---|---|
| Element-ID | 35% | Levenshtein-Distanz |
| Sichtbarer Text | 25% | Levenshtein-Distanz |
| CSS-Klassen | 25% | Jaccard-Index |
| Position (x, y) | 15% | Euklidische Distanz (normiert) |

## Entscheidungslogik

| Konfidenz | Entscheidung | Verhalten |
|---|---|---|
| ≥ 85% | `AUTO_HEAL` | Element wird automatisch verwendet |
| ≥ 50% | `REVIEW` | Element wird zurückgegeben, manuelle Prüfung empfohlen |
| < 50% | `FAIL` | Kein zuverlässiger Match — Exception wird weitergereicht |

Die Schwellenwerte sind über den `ConfidenceDecisionEngine` konfigurierbar.

## Projektstruktur

```
self_healing/
├── __init__.py             # Package-Initialisierung
├── decision_engine.py      # Schwellenwert-Entscheidungslogik
├── element_cache.py        # JSON-basierter Element-Cache
├── element_cache.json      # Persistierter Cache
├── example_test.py         # Demo mit initialem und modifiziertem DOM
├── feature_extractor.py    # DOM-Feature-Extraktion
├── ml_classifier.py        # ML-Modell (Training & Vorhersage)
├── requirements.txt        # Python-Abhängigkeiten
├── selenium_wrapper.py     # SelfHealingDriver (Haupteinstieg)
├── self_healing_engine.py  # Healing-Orchestrierung
├── similarity_engine.py    # Mehrdimensionale Ähnlichkeit
├── training.py             # Synthetische Daten & Modelltraining
└── website/                # Beispiel-Website für Tests
    ├── index.html
    └── styles.css
```

## Lizenz

Dieses Projekt ist für Lern- und Forschungszwecke bestimmt.
