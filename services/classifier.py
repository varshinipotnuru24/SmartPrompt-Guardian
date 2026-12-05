"""Classify tasks with structured LangChain model output."""

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from core.llm import get_llm
from core.prompts import SYSTEM_PROMPT, TASK_ANALYSIS_PROMPT
from core.schemas import TaskAnalysis
from security.input_validator import encode_untrusted_input, validate_task_input


def classify_task(task_description: str) -> TaskAnalysis:
    """
    Classify a task and analyse its automation suitability.

    Args:
        task_description: Description of the user's task.

    Returns:
        A validated TaskAnalysis object.
    """

    cleaned_description = validate_task_input(task_description)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", TASK_ANALYSIS_PROMPT),
        ]
    )

    try:
        structured_llm = get_llm().with_structured_output(
            TaskAnalysis,
            method="json_schema",
        )
        chain = prompt | structured_llm
        result = chain.invoke(
            {"task_description": encode_untrusted_input(cleaned_description)}
        )
    except (OutputParserException, ValidationError) as exc:
        raise RuntimeError(
            "The task classification response could not be validated. Please try again."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "Task classification could not be completed. Please try again."
        ) from exc

    try:
        return TaskAnalysis.model_validate(result)
    except ValidationError as exc:
        raise RuntimeError(
            "The task classification response could not be validated. Please try again."
        ) from exc
