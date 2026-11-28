# airBIH

Predikcija zagađenja zraka (PM2.5) u Sarajevu pomoću LSTM neuronske mreže, na osnovu EEA mjerenja i meteoroloških podataka s aerodroma (METAR). Model dodatno predviđa nepovoljne uslove za slijetanje i poredi se sa zvaničnom evropskom prognozom (CAMS).

Projekat iz predmeta Metode i primjena vještačke inteligencije (ETF Sarajevo).

## Pokretanje

```
pip install -r requirements.txt
python src/download_data.py   # preuzima sirove podatke u data/raw/
python src/export_csv.py      # opcionalno: EEA, METAR i CAMS kao CSV u data/csv/
```

Podaci se ne čuvaju u repozitoriju, nego ih svako preuzme skriptom.

## Struktura

```
src/        skripte
notebooks/  analize i eksperimenti
data/       sirovi i obrađeni podaci (nije u gitu)
```
