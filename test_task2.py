from services.task2_analyzer import analyze_task2
from utils.error_handler import get_safe_error_message

task = """
Develop an AI-assisted medical system that analyses patient
symptoms, medical history, and test results to support doctors
in identifying possible health conditions and suggesting
further examinations. The system must not independently
diagnose patients, prescribe medicines, or make final
treatment decisions.
"""

try:
    result = analyze_task2(task)

    print("\nTASK 2 ANALYSIS SUCCESSFUL")

    print("\nTask Summary:", result.task_summary)

    print("\nAdvantages:", len(result.advantages))
    print("Disadvantages:", len(result.disadvantages))
    print("Risks:", len(result.risks))
    print("Mitigation Strategies:", len(result.mitigation_strategies))
    print("AI-Assisted Activities:", len(result.ai_assisted_activities))
    print("Human-Controlled Decisions:", len(result.human_controlled_decisions))

    print("\nHUMAN OVERSIGHT:")
    print(result.human_oversight)

    print("\nFINAL CONCLUSION:")
    print(result.final_conclusion)

except Exception as error:
    print("TASK 2 TEST FAILED:", get_safe_error_message(error, "Task 2 Analysis"))