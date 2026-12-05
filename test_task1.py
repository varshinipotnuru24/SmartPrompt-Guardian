from core.schemas import Task1Report
from services.task1_analyzer import analyze_task1
from utils.error_handler import get_safe_error_message

task: str = """
Automate an e-commerce customer support system that handles
customer queries, order tracking, product recommendations,
and refund requests. Human approval should be required for
high-value refunds and unusual complaints.
"""


def main() -> None:
    """Run the Task 1 sample analysis when invoked directly."""
    try:
        result: Task1Report = analyze_task1(task)

        print("\nTASK 1 ANALYSIS SUCCESSFUL")
        print("\nTask Summary:", result.task_summary)
        print("\nAutomation Decision:", result.automation_decision)

        print("\nAdvantages:", len(result.advantages))
        print("Risks:", len(result.risks))
        print("Mitigation Strategies:", len(result.mitigation_strategies))
        print(
            "Implementation Recommendations:",
            len(result.implementation_recommendations),
        )

        print("\nFINAL CONCLUSION:")
        print(result.final_conclusion)

    except Exception as error:  # noqa: BLE001 - sanitize external failures.
        print("TASK 1 TEST FAILED:", get_safe_error_message(error, "Task 1 Analysis"))


if __name__ == "__main__":
    main()
