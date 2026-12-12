import json
from pathlib import Path
from datetime import datetime


class Evaluation:
    """
    Modul za evidentiranje rezultata
    testiranja biometrijskog sistema.
    """

    def __init__(self, results_path="results/evaluation.json"):
        self.results_path = Path(results_path)

        self.results_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not self.results_path.exists():
            self.save_results([])

    def load_results(self):
        with open(
            self.results_path,
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)

    def save_results(self, results):
        with open(
            self.results_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                results,
                file,
                ensure_ascii=False,
                indent=4
            )

    def record_result(
        self,
        audio_path,
        actual_speaker,
        identification_result
    ):
        results = self.load_results()

        ranked_results = identification_result["results"]

        best_similarity = (
            ranked_results[0]["similarity"]
            if ranked_results
            else None
        )

        predicted_speaker = identification_result[
            "identified_speaker"
        ]

        correct = predicted_speaker == actual_speaker

        record = {
            "date": datetime.now().isoformat(timespec="seconds"),
            "audio_file": str(audio_path),
            "actual_speaker": actual_speaker,
            "predicted_speaker": predicted_speaker,
            "best_similarity": best_similarity,
            "threshold": identification_result["threshold"],
            "correct": correct
        }

        results.append(record)

        self.save_results(results)

        print("Rezultat testiranja je sačuvan.")

        return record