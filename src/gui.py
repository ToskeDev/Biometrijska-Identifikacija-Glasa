
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from pathlib import Path
from datetime import datetime
import sounddevice as sd
import soundfile as sf
import numpy as np
import json
import threading
import torch

from PIL import Image, ImageTk

from src.audio_processing import load_audio
from src.speaker_recognition import VoiceBiometricSystem
from src.speaker_database import SpeakerDatabase


# OSNOVNA PODESAVANJA

THRESHOLD = 0.60
SAMPLE_RATE = 16000
MICROPHONE_DEVICE = 1

RECORDINGS_DIR = Path("data/recordings")
RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)


class VoiceBiometricGUI:

    def __init__(self, root):

        self.root = root
        self.root.title("VOICE BIOMETRIC SYSTEM")
        self.root.geometry("950x700")
        self.root.minsize(800, 600)

        self.database = SpeakerDatabase()
        self.model = None

        self.recording_stream = None
        self.recorded_audio = []
        self.last_recording_path = None
        self.is_recording = False

        self.speaker_var = tk.StringVar()
        self.expected_speaker_var = tk.StringVar()
        self.status_var = tk.StringVar(
            value="Sistem se pokrece..."
        )

        self.create_interface()
        self.load_model()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.on_close
        )

    # UCITAVANJE MODELA

    def load_model(self):

        try:
            self.model = VoiceBiometricSystem()
            self.status_var.set("ECAPA-TDNN model je spreman.")
            self.refresh_database()

        except Exception as error:
            messagebox.showerror(
                "Greska",
                f"Model nije mogao da se ucita:\n{error}"
            )

    # GLAVNI INTERFEJS

    def create_interface(self):

        title = ttk.Label(
            self.root,
            text="VOICE BIOMETRIC SYSTEM",
            font=("Arial", 20, "bold")
        )
        title.pack(pady=15)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        self.registration_tab = ttk.Frame(self.notebook)
        self.samples_tab = ttk.Frame(self.notebook)
        self.identification_tab = ttk.Frame(self.notebook)
        self.database_tab = ttk.Frame(self.notebook)

        self.notebook.add(
            self.registration_tab,
            text="Registracija govornika"
        )

        self.notebook.add(
            self.samples_tab,
            text="Dodavanje uzoraka"
        )

        self.notebook.add(
            self.identification_tab,
            text="Identifikacija"
        )

        self.notebook.add(
            self.database_tab,
            text="Baza govornika"
        )

        self.create_registration_tab()
        self.create_samples_tab()
        self.create_identification_tab()
        self.create_database_tab()

        ttk.Label(
            self.root,
            textvariable=self.status_var
        ).pack(pady=5)

        footer = ttk.Frame(self.root)
        footer.pack(fill="x", padx=15, pady=8)

        ttk.Label(
            footer,
            text="Stefan Tosic | 2D1/0003/26"
        ).pack(side="left")

        logo_path = Path(__file__).resolve().parent.parent / "assets" / "logo.png"

        if logo_path.exists():
            try:
                image = Image.open(logo_path)
                image.thumbnail((65, 75))
                self.logo_image = ImageTk.PhotoImage(image)

                ttk.Label(
                    footer,
                    image=self.logo_image
                ).pack(side="right")

            except Exception:
                pass

    # REGISTRACIJA GOVORNIKA

    def create_registration_tab(self):

        ttk.Label(
            self.registration_tab,
            text="REGISTRACIJA NOVOG GOVORNIKA",
            font=("Arial", 15, "bold")
        ).pack(pady=25)

        ttk.Label(
            self.registration_tab,
            text="Unesite ime ili oznaku govornika:"
        ).pack(pady=8)

        self.registration_name = ttk.Entry(
            self.registration_tab,
            width=40
        )
        self.registration_name.pack(pady=8)

        ttk.Button(
            self.registration_tab,
            text="IZABERI AUDIO FAJL I REGISTRUJ",
            command=self.register_speaker
        ).pack(pady=20)

        ttk.Label(
            self.registration_tab,
            text="Podrzani format: WAV"
        ).pack(pady=5)

    def register_speaker(self):

        if self.model is None:
            messagebox.showerror(
                "Greska",
                "Model nije ucitan."
            )
            return

        name = self.registration_name.get().strip()

        if not name:
            messagebox.showwarning(
                "Upozorenje",
                "Unesite ime govornika."
            )
            return

        if name in self.database.get_speakers():
            messagebox.showwarning(
                "Upozorenje",
                "Govornik vec postoji u bazi."
            )
            return

        audio_path = filedialog.askopenfilename(
            title="Izaberite audio snimak",
            filetypes=[("WAV audio", "*.wav")]
        )

        if not audio_path:
            return

        try:
            audio, sample_rate = load_audio(audio_path)

            embedding = self.model.extract_embedding(audio)

            self.database.register_speaker(
                name,
                embedding
            )

            messagebox.showinfo(
                "Uspeh",
                f"Govornik {name} je uspesno registrovan."
            )

            self.registration_name.delete(0, tk.END)
            self.refresh_database()

        except Exception as error:
            messagebox.showerror(
                "Greska pri registraciji",
                str(error)
            )

    # DODAVANJE UZORAKA

    def create_samples_tab(self):

        ttk.Label(
            self.samples_tab,
            text="DODAVANJE GLASOVNIH UZORAKA",
            font=("Arial", 15, "bold")
        ).pack(pady=15)

        ttk.Label(
            self.samples_tab,
            text="Izaberite registrovanog govornika:"
        ).pack(pady=5)

        self.speaker_combo = ttk.Combobox(
            self.samples_tab,
            textvariable=self.speaker_var,
            state="readonly",
            width=35
        )
        self.speaker_combo.pack(pady=8)

        ttk.Button(
            self.samples_tab,
            text="DODAJ UZORAK IZ WAV FAJLA",
            command=self.add_sample_from_file
        ).pack(pady=10)

        ttk.Separator(
            self.samples_tab,
            orient="horizontal"
        ).pack(fill="x", padx=40, pady=15)

        ttk.Label(
            self.samples_tab,
            text="SNIMANJE PREKO MIKROFONA",
            font=("Arial", 12, "bold")
        ).pack(pady=8)

        ttk.Button(
            self.samples_tab,
            text="ZAPOCNI SNIMANJE",
            command=self.start_recording
        ).pack(pady=6)

        ttk.Button(
            self.samples_tab,
            text="ZAUSTAVI SNIMANJE",
            command=self.stop_recording
        ).pack(pady=6)

        ttk.Button(
            self.samples_tab,
            text="PRESLUSAJ SNIMAK",
            command=self.play_sample
        ).pack(pady=6)

        ttk.Button(
            self.samples_tab,
            text="ZAUSTAVI REPRODUKCIJU",
            command=self.stop_playback
        ).pack(pady=6)

        ttk.Button(
            self.samples_tab,
            text="DODAJ GLASOVNI UZORAK",
            command=self.add_recorded_sample
        ).pack(pady=15)

    def refresh_speaker_combo(self):

        if hasattr(self, "speaker_combo"):
            speakers = self.database.get_speakers()

            self.speaker_combo["values"] = speakers

            if speakers:
                if self.speaker_var.get() not in speakers:
                    self.speaker_var.set(speakers[0])
            else:
                self.speaker_var.set("")

    def add_sample_from_file(self):

        if self.model is None:
            return

        name = self.speaker_var.get()

        if not name:
            messagebox.showwarning(
                "Upozorenje",
                "Izaberite govornika."
            )
            return

        audio_path = filedialog.askopenfilename(
            title="Izaberite audio uzorak",
            filetypes=[("WAV audio", "*.wav")]
        )

        if not audio_path:
            return

        try:
            audio, sample_rate = load_audio(audio_path)

            embedding = self.model.extract_embedding(audio)

            self.database.add_embedding(
                name,
                embedding
            )

            messagebox.showinfo(
                "Uspeh",
                f"Novi uzorak je dodat govorniku {name}."
            )

            self.refresh_database()

        except Exception as error:
            messagebox.showerror(
                "Greska",
                str(error)
            )

    # SNIMANJE MIKROFONOM

    def start_recording(self):

        if self.is_recording:
            return

        self.recorded_audio = []
        self.last_recording_path = None

        try:

            def audio_callback(indata, frames, time_info, status):

                if status:
                    print(status)

                self.recorded_audio.append(
                    indata.copy()
                )

            self.recording_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=MICROPHONE_DEVICE,
                callback=audio_callback
            )

            self.recording_stream.start()
            self.is_recording = True

            self.status_var.set(
                "Snimanje je u toku..."
            )

        except Exception as error:
            self.is_recording = False

            messagebox.showerror(
                "Greska mikrofona",
                str(error)
            )

    def stop_recording(self):

        if not self.is_recording:
            return

        try:

            self.recording_stream.stop()
            self.recording_stream.close()
            self.recording_stream = None

            self.is_recording = False

            if not self.recorded_audio:
                messagebox.showwarning(
                    "Upozorenje",
                    "Nije zabelezen audio signal."
                )
                return

            audio = np.concatenate(
                self.recorded_audio,
                axis=0
            )

            if len(audio) / SAMPLE_RATE < 2:
                messagebox.showwarning(
                    "Upozorenje",
                    "Snimak mora trajati najmanje 2 sekunde."
                )
                return

            filename = (
                "snimak_"
                + datetime.now().strftime("%Y%m%d_%H%M%S")
                + ".wav"
            )

            self.last_recording_path = RECORDINGS_DIR / filename

            sf.write(
                str(self.last_recording_path),
                audio,
                SAMPLE_RATE,
                subtype="PCM_16"
            )

            self.status_var.set(
                "Snimak je sacuvan. Mozete ga preslusati."
            )

            messagebox.showinfo(
                "Snimanje zavrseno",
                "Snimak je uspesno sacuvan."
            )

        except Exception as error:

            self.is_recording = False

            messagebox.showerror(
                "Greska",
                str(error)
            )

    def play_sample(self):

        if self.last_recording_path is None:
            messagebox.showwarning(
                "Upozorenje",
                "Prvo napravite snimak."
            )
            return

        try:

            audio, sample_rate = sf.read(
                str(self.last_recording_path),
                dtype="float32"
            )

            sd.play(
                audio,
                samplerate=sample_rate
            )

        except Exception as error:
            messagebox.showerror(
                "Greska reprodukcije",
                str(error)
            )

    def stop_playback(self):

        try:
            sd.stop()
        except Exception:
            pass

    def add_recorded_sample(self):

        if self.model is None:
            return

        name = self.speaker_var.get()

        if not name:
            messagebox.showwarning(
                "Upozorenje",
                "Izaberite govornika."
            )
            return

        if self.last_recording_path is None:
            messagebox.showwarning(
                "Upozorenje",
                "Prvo napravite snimak."
            )
            return

        try:

            audio, sample_rate = load_audio(
                str(self.last_recording_path)
            )

            embedding = self.model.extract_embedding(audio)

            self.database.add_embedding(
                name,
                embedding
            )

            messagebox.showinfo(
                "Uspeh",
                f"Glasovni uzorak dodat govorniku {name}."
            )

            self.refresh_database()

        except Exception as error:
            messagebox.showerror(
                "Greska",
                str(error)
            )

    # IDENTIFIKACIJA GOVORNIKA

    def create_identification_tab(self):

        ttk.Label(
            self.identification_tab,
            text="BIOMETRIJSKA IDENTIFIKACIJA",
            font=("Arial", 15, "bold")
        ).pack(pady=15)
    
        ttk.Label(
            self.identification_tab,
            text="Izaberite očekivani identitet:"
        ).pack(pady=5)

        self.expected_speaker_combo = ttk.Combobox(
            self.identification_tab,
            textvariable=self.expected_speaker_var,
            state="readonly",
            width=35
        )

        self.expected_speaker_combo.pack(pady=5)

        self.expected_speaker_combo["values"] = (
            self.database.get_speakers() + ["Nepoznat govornik"]
        )

        ttk.Button(
            self.identification_tab,
            text="IZABERI SNIMAK I IDENTIFIKUJ",
            command=self.identify_speaker
        ).pack(pady=10)

        self.result_text = tk.Text(
            self.identification_tab,
            height=18,
            width=90,
            font=("Consolas", 10),
            wrap="word"
        )

        self.result_text.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        ttk.Button(
            self.identification_tab,
            text="Sačuvaj izveštaj",
            command=self.save_report
        ).pack(pady=10)

    
    def identify_speaker(self):

        if self.model is None:
            return

        expected_speaker = self.expected_speaker_var.get()

        if not expected_speaker:
            messagebox.showwarning(
                "Upozorenje",
                "Prvo izaberite ocekivanog govornika."
            )
            return

        audio_path = filedialog.askopenfilename(
            title="Izaberite snimak za identifikaciju",
            filetypes=[("WAV audio", "*.wav")]
        )

        if not audio_path:
            return

        try:

            audio, sample_rate = load_audio(audio_path)

            test_embedding = self.model.extract_embedding(audio)

            speakers = self.database.get_speakers()

            if not speakers:
                messagebox.showwarning(
                    "Upozorenje",
                    "Baza govornika je prazna."
                )
                return

            results = []

            for speaker in speakers:

                embeddings = self.database.get_embeddings(speaker)

                if not embeddings:
                    continue

                average_embedding = torch.stack(
                    embeddings
                ).mean(dim=0)

                similarity = self.model.compare_embeddings(
                    test_embedding,
                    average_embedding
                )

                results.append((speaker, similarity))

            results.sort(
                key=lambda item: item[1],
                reverse=True
            )

            if not results:
                messagebox.showwarning(
                    "Upozorenje",
                    "Nema dostupnih glasovnih uzoraka."
                )
                return

            best_speaker, best_similarity = results[0]

            if best_similarity >= THRESHOLD:
                identified = best_speaker
            else:
                identified = "Nepoznat govornik"

            correct = identified == expected_speaker

            # AUTOMATSKO CUVA NJE REZULTATA

            evaluation_file = Path("results/evaluation.json")
            evaluation_file.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            if evaluation_file.exists():
                with open(
                    evaluation_file,
                    "r",
                    encoding="utf-8-sig"
                ) as file:
                    evaluation_results = json.load(file)
            else:
                evaluation_results = []

            if not isinstance(evaluation_results, list):
                raise ValueError(
                    "Datoteka evaluation.json nema ocekivanu strukturu."
                )

            new_result = {
                "date": datetime.now().isoformat(timespec="seconds"),
                "audio_file": str(audio_path),
                "actual_speaker": expected_speaker,
                "predicted_speaker": identified,
                "best_similarity": best_similarity,
                "threshold": THRESHOLD,
                "correct": correct
            }

            evaluation_results.append(new_result)

            with open(
                evaluation_file,
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    evaluation_results,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            # PRIKAZ REZULTATA

            output = []

            output.append(
                "REZULTAT BIOMETRIJSKE IDENTIFIKACIJE"
            )
            output.append("=" * 45)
            output.append("")
            output.append(
                f"Ocekivani govornik: {expected_speaker}"
            )
            output.append(
                f"Identifikovani govornik: {identified}"
            )
            output.append(
                f"Prag slicnosti: {THRESHOLD:.2f}"
            )
            output.append("")
            output.append("REZULTATI POREDJENJA:")
            output.append("-" * 35)

            for speaker, similarity in results:
                output.append(
                    f"{speaker}: {similarity * 100:.2f}%"
                )

            output.append("")
            output.append(
                f"Najbolji rezultat: {best_similarity * 100:.2f}%"
            )
            output.append("")

            if correct:
                output.append("ODLUKA: ISPRAVNA")
            else:
                output.append("ODLUKA: POGRESNA")

            output.append("")
            output.append(
                "Rezultat je automatski sacuvan u evaluation.json."
            )

            self.result_text.delete(
                "1.0",
                tk.END
            )

            self.result_text.insert(
                tk.END,
                "\n".join(output)
            )

            self.status_var.set(
                f"Identifikacija zavrsena: {identified}"
            )

        except Exception as error:

            messagebox.showerror(
                "Greska identifikacije",
                str(error)
            )


    # CUVANJE IZVESTAJA

    def save_report(self):

        evaluation_file = Path(
            "results/evaluation.json"
        )

        additional_file = Path(
            "results/additional_tests.json"
        )

        try:

            if evaluation_file.exists():

                with open(
                    evaluation_file,
                    "r",
                    encoding="utf-8-sig"
                ) as file:
                    results = json.load(file)

            else:
                results = []

            if additional_file.exists():

                with open(
                    additional_file,
                    "r",
                    encoding="utf-8-sig"
                ) as file:
                    additional_tests = json.load(file)

            else:
                additional_tests = []

            lines = []

            lines.append("=" * 55)
            lines.append(
                "IZVESTAJ O BIOMETRIJSKOJ IDENTIFIKACIJI"
            )
            lines.append("ECAPA-TDNN MODEL")
            lines.append("=" * 55)

            lines.append("")
            lines.append("1. FORMALNA EVALUACIJA")
            lines.append("-" * 40)

            if results:

                total = len(results)

                correct = sum(
                    1 for result in results
                    if result["correct"]
                )

                incorrect = total - correct
                accuracy = correct / total * 100

                lines.append(
                    f"Ukupan broj testova: {total}"
                )
                lines.append(
                    f"Ispravne odluke: {correct}"
                )
                lines.append(
                    f"Pogresne odluke: {incorrect}"
                )
                lines.append(
                    f"Uspesnost sistema: {accuracy:.2f}%"
                )

                for index, result in enumerate(
                    results,
                    start=1
                ):

                    lines.append("")
                    lines.append(f"Test broj {index}")

                    lines.append(
                        f"Stvarni identitet: "
                        f"{result['actual_speaker']}"
                    )

                    lines.append(
                        f"Predvidjeni identitet: "
                        f"{result['predicted_speaker']}"
                    )

                    lines.append(
                        f"Slicnost: "
                        f"{result['best_similarity'] * 100:.2f}%"
                    )

                    lines.append(
                        f"Prag: {result['threshold']:.2f}"
                    )

                    lines.append(
                        f"Ispravna odluka: {result['correct']}"
                    )

            else:
                lines.append(
                    "Nema formalnih rezultata."
                )

            lines.append("")
            lines.append("2. DODATNI NEZAVISNI TESTOVI")
            lines.append("-" * 40)

            if additional_tests:

                for index, result in enumerate(
                    additional_tests,
                    start=1
                ):

                    lines.append("")
                    lines.append(
                        f"Dodatni test broj {index}"
                    )

                    lines.append(
                        f"Datum: {result['date']}"
                    )

                    lines.append(
                        f"Stvarni identitet: "
                        f"{result['actual_speaker']}"
                    )

                    lines.append(
                        f"Prepoznati identitet: "
                        f"{result['predicted_speaker']}"
                    )

                    lines.append(
                        f"Slicnost sa najboljim kandidatom: "
                        f"{result['best_similarity'] * 100:.2f}%"
                    )

                    lines.append(
                        f"Slicnost sa drugim govornikom: "
                        f"{result['second_speaker_similarity'] * 100:.2f}%"
                    )

                    lines.append(
                        f"Prag: {result['threshold']:.2f}"
                    )

                    lines.append(
                        f"Ispravna odluka: {result['correct']}"
                    )

            else:
                lines.append(
                    "Nema dodatnih nezavisnih testova."
                )

          
            report_text = "\n".join(lines)

            save_path = filedialog.asksaveasfilename(
                title="Sacuvaj izvestaj",
                defaultextension=".txt",
                initialfile=(
                    "Izvestaj_biometrijske_identifikacije.txt"
                ),
                filetypes=[
                    ("Tekstualni dokument", "*.txt")
                ]
            )

            if not save_path:
                return

            with open(
                save_path,
                "w",
                encoding="utf-8-sig"
            ) as file:
                file.write(report_text)

            messagebox.showinfo(
                "Uspeh",
                f"Izvestaj je sacuvan:\n{save_path}"
            )

        except Exception as error:

            messagebox.showerror(
                "Greska pri cuvanju izvestaja",
                str(error)
            )

    # BAZA GOVORNIKA

    def create_database_tab(self):

        ttk.Label(
            self.database_tab,
            text="REGISTROVANI GOVORNICI",
            font=("Arial", 15, "bold")
        ).pack(pady=15)

        self.speaker_table = ttk.Treeview(
            self.database_tab,
            columns=("speaker", "samples"),
            show="headings"
        )

        self.speaker_table.heading(
            "speaker",
            text="Govornik"
        )

        self.speaker_table.heading(
            "samples",
            text="Broj glasovnih uzoraka"
        )

        self.speaker_table.column(
            "speaker",
            width=300,
            anchor="center"
        )

        self.speaker_table.column(
            "samples",
            width=200,
            anchor="center"
        )

        self.speaker_table.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        ttk.Button(
            self.database_tab,
            text="OSVEZI BAZU",
            command=self.refresh_database
        ).pack(pady=10)

        self.refresh_database()

    def refresh_database(self):

        if not hasattr(self, "speaker_table"):
            return

        for item in self.speaker_table.get_children():
            self.speaker_table.delete(item)

        try:

            speakers = self.database.get_speakers()

            for speaker in speakers:

                embeddings = self.database.get_embeddings(
                    speaker
                )

                self.speaker_table.insert(
                    "",
                    tk.END,
                    values=(
                        speaker,
                        len(embeddings)
                    )
                )

            self.refresh_speaker_combo()

        except Exception as error:

            messagebox.showerror(
                "Greska baze",
                str(error)
            )

    # ZATVARANJE APLIKACIJE

    def on_close(self):

        if self.recording_stream is not None:

            try:
                self.recording_stream.stop()
                self.recording_stream.close()

            except Exception:
                pass

        self.stop_playback()
        self.root.destroy()


if __name__ == "__main__":

    root = tk.Tk()
    app = VoiceBiometricGUI(root)
    root.mainloop()


