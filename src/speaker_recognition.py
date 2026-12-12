
import torch
import torch.nn.functional as F

from speechbrain.utils.fetching import LocalStrategy
from speechbrain.inference.speaker import SpeakerRecognition


# Podešavanja ECAPA-TDNN modela
MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_DIRECTORY = "models/ecapa_tdnn"


class VoiceBiometricSystem:
    """
    Sistem za biometrijsku identifikaciju osoba
    na osnovu karakteristika glasa.
    """

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Učitavanje ECAPA-TDNN modela...")
        print(f"Uređaj: {self.device}")

        self.model = SpeakerRecognition.from_hparams(
    source=MODEL_SOURCE,
    savedir=MODEL_DIRECTORY,
    run_opts={"device": self.device},
    local_strategy=LocalStrategy.COPY
        )

        print("ECAPA-TDNN model je uspešno učitan.")

    def extract_embedding(self, audio_signal):
        """
        Pretvara audio-signal u biometrijski embedding.
        """

        waveform = torch.tensor(
            audio_signal,
            dtype=torch.float32,
            device=self.device
        )

        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)

        with torch.no_grad():
            embedding = self.model.encode_batch(waveform)

        return embedding.squeeze().cpu()

    def compare_embeddings(self, embedding1, embedding2):
        """
        Poredi dva biometrijska embedding-a
        pomoću kosinusne sličnosti.
        """

        embedding1 = embedding1.float().reshape(1, -1)
        embedding2 = embedding2.float().reshape(1, -1)

        similarity = F.cosine_similarity(
            embedding1,
            embedding2
        )

        return similarity.item()


if __name__ == "__main__":
    print("Modul za biometrijsko prepoznavanje je spreman.")
