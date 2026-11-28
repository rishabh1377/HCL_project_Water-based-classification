# AI-Based Water Quality Classification

Embedded Systems & IoT project (software simulation) by **Rishabh** (Student ID 2300320310155).

A Python program that generates simulated water-quality sensor readings (pH, turbidity, TDS, temperature), trains a
**Random Forest** classifier and predicts whether water is **Good**, **Moderate** or **Poor**.

> **Scope note:** this is a software simulation. It uses synthetic data and no physical ESP32 or sensors. The 99% accuracy
> shows agreement with the rule-generated labels; it is not evidence that real water is safe to drink.

## Results
| Item | Value |
|---|---|
| Records | 1,200 synthetic (400 per class) |
| Train / test | 900 / 300 (stratified) |
| Model | Random Forest, 200 trees |
| Test accuracy | **99.00%** (297 of 300) |
| Automated tests | 25 of 25 passed |

## Project structure
```
.
├── water_quality_classifier.py   # data generation, training, evaluation, predictions
├── requirements.txt
├── data/                         # generated CSV dataset
├── outputs/                      # model, metrics, predictions, console logs
├── tests/test_water_quality.py   # unit + system tests
├── docs/                         # Problem Statement, SRS, architecture, test report, deck, final report
└── screenshots/                  # run and test screenshots
```

## Setup and usage
Requires Python 3.10 or later.
```bash
python -m pip install -r requirements.txt
python water_quality_classifier.py
```
The program prints the metrics and writes all files into `data/` and `outputs/`.

## Run the tests
```bash
python -m unittest discover -s tests -v
```

## Classification rules (BIS IS 10500:2012 limits)
| Class | Rule |
|---|---|
| Good | pH 6.5-8.5, turbidity <= 1 NTU, TDS <= 500 mg/L |
| Moderate | pH 6.5-8.5, turbidity <= 5 NTU, TDS <= 2000 mg/L, and turbidity and/or TDS above the acceptable limit |
| Poor | pH outside 6.5-8.5, or turbidity > 5 NTU, or TDS > 2000 mg/L |

## Documentation
See the `docs/` folder: Problem Statement, SRS, architecture diagram, test report, presentation deck and final project report.

## Future scope
ESP32 with calibrated sensors -> Wi-Fi/MQTT (HiveMQ) -> this classifier -> Node-RED dashboard and alerts.

## Demo video
Add the link here after uploading: `<demo-video-link>`

## Version
v1.0
