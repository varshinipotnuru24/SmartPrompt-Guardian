from core.schemas import Task3Report
from services.task3_analyzer import analyze_task3
from utils.error_handler import get_safe_error_message


def main() -> None:
    """Run the Task 3 sample analysis when invoked directly."""
    try:
        result: Task3Report = analyze_task3("MEDIUM")

        print("\nTASK 3 ANALYSIS SUCCESSFUL")

        print("\nCriticality Level:", result.criticality_level)

        print("\nComparison Points:", len(result.comparison_points))

        for index, point in enumerate(result.comparison_points, start=1):
            print(f"\nComparison {index}: {point.comparison_area}")
            print("Classical AI:", point.classical_ai)
            print("Quantum Computing:", point.quantum_computing)
            print("Practical Verdict:", point.practical_verdict)

        print("\nAI Suitability:")
        print(result.ai_suitability)

        print("\nQuantum Suitability:")
        print(result.quantum_suitability)

        print("\nLimitations:", len(result.limitations))
        print("Safety Considerations:", len(result.safety_considerations))

        print("\nFINAL RECOMMENDATION:")
        print(result.final_recommendation)

    except Exception as error:  # noqa: BLE001 - sanitize external failures.
        print("TASK 3 TEST FAILED:", get_safe_error_message(error, "Task 3 Analysis"))


if __name__ == "__main__":
    main()
