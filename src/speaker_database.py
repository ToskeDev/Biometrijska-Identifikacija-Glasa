import json
import torch

from pathlib import Path


class SpeakerDatabase:
    """
    Baza podataka za čuvanje biometrijskih
    karakteristika registrovanih govornika.
    """

    def __init__(self, database_path="data/speakers.json"):
        self.database_path = Path(database_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not self.database_path.exists():
            self.save_database({})

    def load_database(self):
        with open(
            self.database_path,
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)

    def save_database(self, database):
        with open(
            self.database_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                database,
                file,
                ensure_ascii=False,
                indent=4
            )

    def register_speaker(self, name, embedding):
        database = self.load_database()

        if name in database:
            raise ValueError(
                f"Govornik '{name}' je već registrovan."
            )

        database[name] = {
            "embeddings": [
                embedding.detach().cpu().float().tolist()
            ]
        }

        self.save_database(database)

        print(f"Govornik '{name}' je uspešno registrovan.")

    def add_embedding(self, name, embedding):
        database = self.load_database()

        if name not in database:
            raise ValueError(
                f"Govornik '{name}' nije pronađen u bazi."
            )

        database[name]["embeddings"].append(
            embedding.detach().cpu().float().tolist()
        )

        self.save_database(database)

        print(
            f"Novi glasovni uzorak dodat za govornika '{name}'."
        )

    def get_speakers(self):
        database = self.load_database()
        return list(database.keys())

    def get_embeddings(self, name):
        database = self.load_database()

        if name not in database:
            raise ValueError(
                f"Govornik '{name}' nije pronađen u bazi."
            )

        return [
            torch.tensor(embedding, dtype=torch.float32)
            for embedding in database[name]["embeddings"]
        ]