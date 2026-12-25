# airBIH

Predikcija zagađenja zraka (PM2.5) u Sarajevu pomoću neuronskih mreža LSTM i GRU, na osnovu EEA mjerenja i meteoroloških podataka s aerodroma Sarajevo (METAR). Model se poredi s jednostavnom prognozom i sa zvaničnom evropskom prognozom CAMS.

Projekat iz predmeta Metode i primjena vještačke inteligencije, Elektrotehnički fakultet Sarajevo.

## Kako je projekat organizovan

Razvoj (analiza podataka, čišćenje, treniranje i evaluacija modela) radi se u **jednom Colab notebooku**, podijeljenom po poglavljima dokumentacije. Notebook sam preuzima podatke, pa ne treba ništa instalirati.

Na kraju se istrenirani model preuzima iz Colaba i dodaje u repo, gdje ga koristi korisnički interfejs.

```
notebooks/
  airBIH_colab.ipynb   glavni notebook: podaci, analiza, model, evaluacija
src/
  download_data.py     preuzimanje sirovih podataka za lokalni rad
  export_csv.py        izvoz sirovih podataka u CSV
model/                 istrenirani model i parametri pripreme podataka (dodaje se na kraju)
ui/                    korisnički interfejs (dodaje se na kraju)
```

## Pokretanje u Colabu

Otvori notebook direktno s GitHuba:

https://colab.research.google.com/github/kazaz03/airBIH/blob/main/notebooks/airBIH_colab.ipynb

Zatim **Runtime → Run all**. Izmjene se čuvaju nazad u repo preko **File → Save a copy in GitHub**.

## Pokretanje lokalno

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m notebook notebooks/airBIH_colab.ipynb
```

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

Podaci se ne čuvaju u repozitoriju.
