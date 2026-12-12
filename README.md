# Biometrijska identifikacija osoba na osnovu glasa

## 1. Opis projekta

Projekat predstavlja implementaciju sistema za biometrijsku identifikaciju osoba na osnovu karakteristika glasa, primenom ECAPA-TDNN modela.

Sistem koristi unapred obuceni model iz biblioteke SpeechBrain za izdvajanje biometrijskih karakteristika govornika.

## 2. Cilj projekta

Cilj projekta je razvoj sistema koji omogucava registraciju govornika, cuvanje njihovih biometrijskih karakteristika i identifikaciju poznatih i nepoznatih govornika na osnovu audio-snimaka.

## 3. Koriscene tehnologije

- Python 3.11
- PyTorch
- SpeechBrain
- ECAPA-TDNN
- NumPy
- SoundFile
- SoundDevice
- Tkinter
- Pillow

## 4. Funkcionalnosti sistema

- Registracija novog govornika.
- Dodavanje dodatnih glasovnih uzoraka.
- Snimanje glasa pomocu mikrofona.
- Preslusavanje snimljenih uzoraka.
- Izdvajanje biometrijskih karakteristika glasa.
- Identifikacija registrovanih govornika.
- Odbacivanje nepoznatih govornika.
- Poredjenje biometrijskih karakteristika.
- Evidentiranje rezultata testiranja.
- Generisanje izvestaja o evaluaciji.
- Pregled baze registrovanih govornika.

## 5. Metod rada

Audio-signal se ucitava i obradjuje. Stereo-snimak se pretvara u mono format, a frekvencija uzorkovanja prilagodjava se na 16 kHz.

ECAPA-TDNN model izdvaja embedding vektor koji predstavlja karakteristike glasa govornika.

Za poredjenje embedding vektora koristi se kosinusna slicnost.

Sistem poredi karakteristike testnog snimka sa karakteristikama registrovanih govornika i na osnovu praga slicnosti donosi odluku o identitetu govornika.

## 6. Organizacija projekta

- `src/` – izvorni Python kod aplikacije.
- `audio_processing.py` – obrada audio-signala.
- `speaker_recognition.py` – izdvajanje biometrijskih karakteristika.
- `speaker_database.py` – upravljanje bazom govornika.
- `speaker_identification.py` – identifikacija govornika.
- `evaluation.py` – evidentiranje evaluacije.
- `evaluation_report.py` – generisanje izvestaja.
- `gui.py` – graficki korisnicki interfejs.
- `requirements.txt` – spisak potrebnih Python biblioteka.

## 7. Instalacija

Potrebni su Python 3.11 i operativni sistem Windows.

Kreiranje virtuelnog okruzenja:

    py -3.11 -m venv .venv

Aktiviranje virtuelnog okruzenja:

    .venv\Scripts\activate

Instalacija potrebnih biblioteka:

    python -m pip install --upgrade pip
    pip install -r requirements.txt

## 8. Pokretanje aplikacije

Iz glavnog direktorijuma projekta pokrenuti:

    python -m src.gui

Prilikom prvog pokretanja ECAPA-TDNN model moze biti automatski preuzet.

## 9. Privatnost i bezbednost

Javna verzija repozitorijuma ne sadrzi licne glasovne snimke, bazu biometrijskih podataka niti rezultate koji mogu otkriti identitet testiranih osoba.

Za testiranje sistema koristiti iskljucivo sopstvene audio-snimke ili snimke osoba koje su dale saglasnost.

## 10. Namena projekta

Projekat je realizovan u obrazovne i istrazivacke svrhe u okviru master akademskih studija.


## 11. Korisceni izvori

- Komiljon Mukhammadiev, Speaker-Verification-GUI:
  https://github.com/Mrkomiljon/Speaker-Verification-GUI
