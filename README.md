# ium-projekt

![CI](https://github.com/NikodemGebicki/ium-projekt/actions/workflows/ci.yml/badge.svg)

Projekt laboratoryjny z przedmiotu Inżynieria uczenia maszynowego. Klasyfikacja zbioru wine pipeline'em scikit-learn podzielonym na moduły, uruchamiany lokalnie, w Dockerze i w CI.

## Struktura

- `src/data_prep.py` – wczytanie i podział danych
- `src/train.py` – trening i zapis modelu do `models/`
- `src/evaluate.py` – ewaluacja i zapis metryk do `results/`
- `tests/` – testy pytest
- `experiments/` – kod z laboratoriów 1 i 2
- `lab4-docker/` – ćwiczenia z podstaw Dockera
- `Dockerfile`, `docker-compose.yml`, `visualize/` – konteneryzacja pipeline'u
- `.github/workflows/ci.yml` – GitHub Actions

## Uruchomienie

```
cp .env.example .env
python src/data_prep.py
python src/train.py
python src/evaluate.py
python -m pytest
```

albo w Dockerze:

```
docker compose up
```
