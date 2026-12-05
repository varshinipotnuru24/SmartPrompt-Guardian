from langchain_core.prompts import ChatPromptTemplate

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
    llm = get_llm()

    structured_llm = llm.with_structured_output(TaskAnalysis)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", TASK_ANALYSIS_PROMPT),
    ])

    chain = prompt | structured_llm

    result = chain.invoke({
        "task_description": encode_untrusted_input(cleaned_description)
    })

    return TaskAnalysis.model_validate(result)