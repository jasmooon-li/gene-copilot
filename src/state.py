import operator
from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage


class GraphState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    user_query: str
    gene_sequence: str
    prediction_result: dict
    retrieved_docs: list
    draft_report: str
    final_report: str
    feedback: str
    revision_number: int
