# Pirmais modelis no nulles

Šis ir neliels ML projekts ar 2 skriptiem:

- `01_tirisana.py` nolasa `titanic.csv`, iztīra datus un saglabā `tirs.csv`.
- `02_modelis.py` nolasa `tirs.csv`, sadala datus train/test un apmāca vienu `scikit-learn` klasifikācijas modeli.

## Prasības

- Python 3.11+

Bibliotēkas:

```bash
python -m pip install pandas scikit-learn
```

## Kā palaist

Ja konsolē parādās `UnicodeEncodeError`, palaid ar UTF-8 izvadi:

```powershell
$env:PYTHONIOENCODING='utf-8'
```

1) Datu tīrīšana:

```bash
python 01_tirisana.py
```

2) Modelis:

```bash
python 02_modelis.py
```

## Repo struktūra

- `titanic.csv` — lejupielādētais fails (oriģinālu nemainām)
- `AVOTS.txt` — saite uz datu avotu
- `01_tirisana.py` — datu tīrīšana
- `02_modelis.py` — modelis
- `tirs.csv` — iztīrītie dati (ģenerē `01_tirisana.py`)
- `rezultati.md` — rezultātu interpretācija

