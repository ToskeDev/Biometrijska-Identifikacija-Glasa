
import json
from pathlib import Path

from src.evaluation import Evaluation


def generate_report():
    evaluation = Evaluation()
    results = evaluation.load_results()

    additional_file = Path("results/additional_tests.json")

    if additional_file.exists():
        with open(additional_file, "r", encoding="utf-8-sig") as file:
            additional_tests = json.load(file)
    else:
        additional_tests = []

    print("\n============================================")
    print(" IZVESTAJ O BIOMETRIJSKOJ IDENTIFIKACIJI")
    print("============================================")

    print("\n1. FORMALNA EVALUACIJA")

    if results:
        total_tests = len(results)
        correct_tests = sum(1 for result in results if result["correct"])
        incorrect_tests = total_tests - correct_tests
        accuracy = correct_tests / total_tests * 100

        print(f"Ukupan broj testova: {total_tests}")
        print(f"Ispravne odluke: {correct_tests}")
        print(f"Pogresne odluke: {incorrect_tests}")
        print(f"Uspesnost: {accuracy:.2f}%")

        for index, result in enumerate(results, start=1):
            print(f"\nTest broj {index}")
            print(f"Stvarni identitet: {result['actual_speaker']}")
            print(f"Predvidjeni identitet: {result['predicted_speaker']}")
            print(f"Slicnost: {result['best_similarity']:.4f}")
            print(f"Prag: {result['threshold']:.2f}")
            print(f"Ispravna odluka: {result['correct']}")
    else:
        print("Nema formalnih rezultata.")

    print("\n2. DODATNI NEZAVISNI TESTOVI")

    if additional_tests:
        for index, result in enumerate(additional_tests, start=1):
            print(f"\nDodatni test broj {index}")
            print(f"Datum: {result['date']}")
            print(f"Stvarni identitet: {result['actual_speaker']}")
            print(f"Prepoznati identitet: {result['predicted_speaker']}")
            print(
                f"Slicnost sa najboljim kandidatom: "
                f"{result['best_similarity'] * 100:.2f}%"
            )
            print(
                f"Slicnost sa drugim govornikom: "
                f"{result['second_speaker_similarity'] * 100:.2f}%"
            )
            print(f"Prag: {result['threshold']:.2f}")
            print(f"Ispravna odluka: {result['correct']}")
    else:
        print("Nema dodatnih nezavisnih testova.")


if __name__ == "__main__":
    generate_report()


