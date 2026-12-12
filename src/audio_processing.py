
import numpy as np
import soundfile as sf
import torchaudio
import torch

from pathlib import Path


# Osnovna podešavanja sistema
TARGET_SAMPLE_RATE = 16000
MIN_AUDIO_DURATION = 2.0


def load_audio(file_path):
    """
    Učitava audio-snimak i priprema ga za biometrijsku obradu.

    Rezultat:
    - mono audio-signal
    - frekvencija uzorkovanja 16000 Hz
    - provera minimalnog trajanja
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Audio-fajl nije pronađen: {file_path}"
        )

    # Učitavanje audio-snimka
    signal, sample_rate = sf.read(file_path)

    # Provera da li je audio-signal prazan
    if signal.size == 0:
        raise ValueError("Audio-snimak je prazan.")

    # Pretvaranje stereo snimka u mono
    if signal.ndim == 2:
        signal = np.mean(signal, axis=1)

    # Provera i normalizacija podataka
    signal = signal.astype(np.float32)

    # Provera minimalnog trajanja snimka
    duration = len(signal) / sample_rate

    if duration < MIN_AUDIO_DURATION:
        raise ValueError(
            f"Snimak mora trajati najmanje "
            f"{MIN_AUDIO_DURATION} sekunde. "
            f"Trenutno trajanje: {duration:.2f} s."
        )

    # Promena frekvencije uzorkovanja na 16000 Hz
    if sample_rate != TARGET_SAMPLE_RATE:
        waveform = torch.from_numpy(signal).unsqueeze(0)

        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=sample_rate,
            new_freq=TARGET_SAMPLE_RATE
        )

        signal = waveform.squeeze(0).numpy()

    # Vraćanje pripremljenog audio-signala
    return signal, TARGET_SAMPLE_RATE


if __name__ == "__main__":
    print("Modul za obradu audio-snimaka je uspešno učitan.")
