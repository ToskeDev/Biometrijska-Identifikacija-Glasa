
import torch

from src.audio_processing import load_audio


class SpeakerIdentifier:
    """
    Modul za biometrijsku identifikaciju govornika
    primenom prosečnog embedding-a i ECAPA-TDNN modela.
    """

    SIMILARITY_THRESHOLD = 0.60

    def __init__(self, voice_system, database):
        self.voice_system = voice_system
        self.database = database

    def identify(self, audio_path):
        # 1. Obrada audio-snimka
        signal, sample_rate = load_audio(audio_path)

        # 2. Izračunavanje embedding-a testnog snimka
        query_embedding = self.voice_system.extract_embedding(signal)

        # 3. Učitavanje registrovanih govornika
        speakers = self.database.get_speakers()

        results = []

        # 4. Poređenje sa prosečnim embedding-om svakog govornika
        for speaker in speakers:
            embeddings = self.database.get_embeddings(speaker)

            # Preskačemo govornika bez registrovanih uzoraka
            if not embeddings:
                continue

            # Izračunavanje prosečnog embedding-a
            average_embedding = torch.stack(embeddings).mean(dim=0)

            # Poređenje testnog i prosečnog embedding-a
            similarity = self.voice_system.compare_embeddings(
                query_embedding,
                average_embedding
            )

            results.append({
                "speaker": speaker,
                "similarity": similarity
            })

        # 5. Rangiranje prema sličnosti
        results.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        # 6. Odluka na osnovu praga sličnosti
        if (
            not results
            or results[0]["similarity"] < self.SIMILARITY_THRESHOLD
        ):
            identified_speaker = "Nepoznat govornik"
        else:
            identified_speaker = results[0]["speaker"]

        return {
            "identified_speaker": identified_speaker,
            "results": results,
            "threshold": self.SIMILARITY_THRESHOLD
        }
