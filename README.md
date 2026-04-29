# Analiza kvalitete podataka i klasifikacija aktivnosti u sklopu projekta HealthChain

## Opis projekta
Ovaj projekt analizira senzorske podatke prikupljene u okviru HealthChain projekta (akcelerometar, žiroskop, magnetometar) s ciljem prepoznavanja razine fizičke aktivnosti pacijenata u bolničkom okruženju. 

Projekt uključuje tri glavna zadatka:
1. **Task 1:** Analiza kvalitete podataka – učitavanje i osnovna statistika, nedostajuće vrijednosti i “invalid” vrijednosti, duplikati i jedinstvenost, kronološki red i integritet vremena, vizualizacije
2. **Task 2:** Klasifikacija aktivnosti – razvijanje pipeline-a koji iz IMU signala daje labelu iz koje dobivamo informaciju je li se pacijent kreće ili miruje 
3. **Task 3:** Finalni LaTeX report – dokument sa svim rezultatima, tablicama i grafovima.

## Cilj projekta

Cilj projekta je razviti reproducibilan pipeline za analizu kvalitete senzorskih podataka
i izgradnju jednostavnog modela strojnog učenja koji klasificira razinu fizičke aktivnosti
pacijenata na temelju IMU senzorskih signala.

## Pipeline projekta


1. **Data Quality Analysis**
   - učitavanje dataset-a
   - provjera nedostajućih i invalid vrijednosti
   - detekcija duplikata
   - provjera kronološkog reda
   - generiranje osnovnih statistika i vizualizacija

2. **Feature Engineering**
   - uklanjanje duplikata timestamp-ova
   - segmentacija vremenskih serija u prozore (~1 s, 50% overlap)
   - izračun statističkih i frekvencijskih značajki iz IMU signala

3. **Model Training**
   - treniranje baseline klasifikacijskog modela
   - podjela na train/test skup
   - evaluacija performansi

4. **Inference**
   - primjena modela na cijeli dataset
   - generiranje oznaka aktivnosti (mirovanje vs kretanje)
   - export rezultata


## Struktura foldera

```
healthchain_project/
├── data/ # healthchain_sensor_data.parquet
├── src/
│ ├── 01_data_quality.py # Analiza kvalitete podataka
│ ├── 02_feature_engineering.py # Preprocessing, windowing, feature engineering
│ ├── 03_train_model.py # Treniranje ML modela
│ ├── 04_inference_and_export.py # Predviđanje i export CSV
├── outputs/
│ ├── data_quality_report/ # Tablice i figure 
│ ├── features.csv # Window features iz Task 2
│ ├── models/ # Spremljeni ML model
│ └── predictions/ # Labeled dataset CSV
├── paper/
│ ├── data_quality_report.tex # Izvještaj iz Task 1
│ ├── paper.tex # Finalni mini seminar
│ ├── references.bib
│ └── figures/
├── requirements.txt
└── README.md
```

## Dataset

- Broj zapisa: 183736  
- Broj atributa: 14 (uključujući `sensor_id`, `datetime`, `date`, `hour`, `timestamp_ms`, `AccX/Y/Z`, `GyroX/Y/Z`, `MagnX/Y/Z`)  
- Sampling frekvencija: ~52 Hz  
- Ograničenja: duplikati timestamp-ova, mogući bias senzora, nedostatak ground-truth oznaka aktivnosti

## Model

Za klasifikaciju aktivnosti koristi se **Logistic Regression** model iz biblioteke scikit-learn.

Model koristi značajke dobivene iz vremenskih prozora IMU signala.

Cilj modela je klasificirati:

- 0 – mirovanje 
- 1 – kretanje 

Evaluacija je provedena na testnom skupu izdvojenom iz generiranih prozora.

## Kako pokrenuti skripte

Preporučuje se kreirati virtualno okruženje i instalirati sve potrebne pakete:

```bash
pip install -r requirements.txt
```

1. **Provjera kvalitete podataka (Task 1)**

```bash
cd src
python 01_data_quality.py
```
Izlaz: tablice i figure u outputs/data_quality_report/

2. **Ekstrakcija značajki i windowing (Task 2)**

```bash
python 02_feature_engineering.py
```
Generira features.csv sa statističkim značajkama po vremenskim prozorima

3. **Treniranje baseline modela**

```bash
python 03_train_model.py
```
Spremljeni model: outputs/models/logreg_model.joblib

4. **Predviđanje i eksport**

```bash
python 04_inference_and_export.py
```
Labeled dataset s novim stupcem activity(per-window output + join nazad na original) spremljen u outputs/predictions/

## Rezultati

Baseline model postiže sljedeće performanse na testnom skupu:

| Metric | Value |
| Accuracy | 95.4% |

Važno je napomenuti da dataset ne sadrži stvarne ground-truth oznake aktivnosti, 
zbog čega se koristi proxy labeling metoda za treniranje modela.

## Reproducibilnost

Projekt je organiziran tako da se svi koraci mogu reproducirati pokretanjem skripti redom:

1. Data quality analiza
2. Feature engineering
3. Treniranje modela
4. Inference i export rezultata

Svi potrebni paketi definirani su u `requirements.txt`.

## Ograničenja

- Dataset ne sadrži stvarne oznake aktivnosti.
- Model je treniran na proxy labelama.
- Mogući su biasi senzora i šum u IMU signalima.

## Mogući budući koraci

Potencijalna poboljšanja uključuju:

- korištenje stvarnih ground-truth oznaka aktivnosti
- testiranje složenijih modela (Random Forest / XGBoost / SVM)
- korištenje dodatnih frekvencijskih značajki
- klasifikaciju više razina aktivnosti (hodanje, sjedenje, ležanje)