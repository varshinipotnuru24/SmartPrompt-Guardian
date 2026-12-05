"""Compare classical AI and quantum computing with scenario safeguards."""

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from core.llm import get_llm
from core.prompts import QUANTUM_COMPARISON_PROMPT, SYSTEM_PROMPT
from core.schemas import QuantumComparison


def compare_ai_and_quantum(criticality_level: str) -> QuantumComparison:
    """
    Compare AI and quantum computing for a given criticality level.
    """

    if not isinstance(criticality_level, str):
        raise ValueError(  # noqa: TRY004 - preserve the validation API contract.
            "Criticality level must be LOW, MEDIUM, or HIGH."
        )

    criticality_level = criticality_level.upper().strip()

    if criticality_level not in {"LOW", "MEDIUM", "HIGH"}:
        raise ValueError("Criticality level must be LOW, MEDIUM, or HIGH.")

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", QUANTUM_COMPARISON_PROMPT),
        ]
    )

    try:
        structured_llm = get_llm().with_structured_output(
            QuantumComparison,
            method="json_schema",
        )
        chain = prompt | structured_llm
        result = chain.invoke({"criticality_level": criticality_level})
    except (OutputParserException, ValidationError) as exc:
        raise RuntimeError(
            "The technology comparison response could not be validated. "
            "Please try again."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "The technology comparison could not be generated. Please try again."
        ) from exc

    try:
        return QuantumComparison.model_validate(result)
    except ValidationError as exc:
        raise RuntimeError(
            "The technology comparison response could not be validated. "
            "Please try again."
        ) from exc
