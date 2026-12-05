from langchain_core.prompts import ChatPromptTemplate

from core.llm import get_llm
from core.prompts import SYSTEM_PROMPT, QUANTUM_COMPARISON_PROMPT
from core.schemas import QuantumComparison


def compare_ai_and_quantum(criticality_level: str) -> QuantumComparison:
    """
    Compare AI and quantum computing for a given criticality level.
    """

    if not isinstance(criticality_level, str):
        raise ValueError("Criticality level must be LOW, MEDIUM, or HIGH.")

    criticality_level = criticality_level.upper().strip()

    if criticality_level not in {"LOW", "MEDIUM", "HIGH"}:
        raise ValueError(
            "Criticality level must be LOW, MEDIUM, or HIGH."
        )

    llm = get_llm()

    structured_llm = llm.with_structured_output(QuantumComparison)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", QUANTUM_COMPARISON_PROMPT),
    ])

    chain = prompt | structured_llm

    result = chain.invoke({
        "criticality_level": criticality_level
    })

    return QuantumComparison.model_validate(result)