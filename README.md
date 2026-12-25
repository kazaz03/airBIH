# airBIH

Prognoza zagađenja zraka (PM2.5) na Ilidži u Sarajevu za naredna 24 sata pomoću neuronskih mreža LSTM i GRU, na osnovu EEA mjerenja i meteoroloških podataka s aerodroma Sarajevo (METAR). Model se poredi s jednostavnom prognozom i sa zvaničnom evropskom prognozom CAMS.

Projekat iz predmeta Metode i primjena vještačke inteligencije, Elektrotehnički fakultet Sarajevo.

**Aplikacija:** https://airbih.onrender.com

## Kako je projekat organizovan

Analiza podataka, čišćenje, treniranje i evaluacija rade se u Colabu. Istrenirane mreže se zatim izvoze u fajl koji koristi web aplikacija, pa aplikacija ništa ne uči, nego samo računa prognozu.

```
notebooks/
  airBIH_colab.ipynb          glavni notebook: podaci, analiza, LSTM i GRU, evaluacija
  airBIH_colab_raniji.ipynb   ranija verzija notebooka (LSTM i GBM)
  airbih_model.py             priprema podataka i model iz ranije verzije
  today.py                    prognoza ranijeg modela u konzoli
  api.py                      web aplikacija (FastAPI)
  gru.py                      priprema ulaza i prognoza GRU modela
  zajednicko.py               čišćenje METAR-a, kategorije zraka i preporuke
  fhmz.py                     preuzimanje PM2.5 mjerenja uživo
  models/gru_ilidza.npz       istrenirani GRU koji koristi aplikacija
  models/airbih.joblib        raniji model
web/                          stranica aplikacije
src/
  download_data.py            preuzimanje sirovih podataka za lokalni rad
  export_csv.py               izvoz sirovih podataka u CSV
```

## Pokretanje u Colabu

Otvori notebook direktno s GitHuba:

https://colab.research.google.com/github/kazaz03/airBIH/blob/main/notebooks/airBIH_colab.ipynb

Rezultati su sačuvani u notebooku, pa se mogu pregledati i bez pokretanja. Za ponovno pokretanje potreban je Google Drive folder `MPVI Projekat` s podacima i sačuvanim rezultatima treniranja.

## Pokretanje lokalno

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m notebook notebooks/airBIH_colab_raniji.ipynb
```

Ovo pokreće raniju verziju. Glavni notebook radi samo u Colabu, jer koristi Google Drive.

## Pokretanje web aplikacije
```
pip install -r requirements-web.txt
uvicorn api:app --app-dir notebooks
```

Web aplikaciji se pristupa na http://localhost:8000

Za objavu na Renderu: build `pip install -r requirements-web.txt`, start `uvicorn api:app --app-dir notebooks --host 0.0.0.0 --port $PORT`.

Prognozu daje GRU (`notebooks/gru.py`), prosjek pet mreža iz `notebooks/models/gru_ilidza.npz`. Mreže su učene na podacima 2021-2023. PM2.5 se uživo preuzima s FHMZ-a, a vrijeme iz METAR izvještaja. Oprezna gornja procjena je 80. percentil greške na podacima iz 2023.

## Podaci

| Izvor | Sadržaj | Uloga |
|---|---|---|
| EEA Air Quality Download Service | satni PM2.5, stanica Sarajevo-Ilidža (BA0043A), 2021-2025 | cilj predikcije |
| Iowa Environmental Mesonet | METAR izvještaji aerodroma Sarajevo (LQSA), 2021-2025 | ulazi modela |
| Open-Meteo (CAMS Europe) | evropska prognoza PM2.5 za lokaciju stanice | samo poređenje |
| FHMZ | PM2.5 uživo, stanica Ilidža | ulaz web aplikacije |

Podaci se ne čuvaju u repozitoriju.
