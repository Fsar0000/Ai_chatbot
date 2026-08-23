
from typing import List, Literal
from pydantic import BaseModel, Field


class QueryClassification(BaseModel):
    """Used to route the user's query through RunnableBranch."""

    category: Literal["programming", "mathematics", "general"] = Field(
        description="The single category that best matches the user's query."
    )


class ChatbotResponse(BaseModel):
    """Final structured response returned to the Streamlit app."""

    answer: str = Field(
        description="The main answer to the user's question."
    )
    summary: str = Field(
        description="A short 1-2 sentence summary of the answer."
    )
    category: Literal["programming", "mathematics", "general"] = Field(
        description="The category the query was routed to by RunnableBranch."
    )
    keywords: List[str] = Field(
        description="3 to 6 short keywords relevant to the answer.",
        min_length=1,
    )
    confidence: float = Field(
        gt=0,
        le=1,
        description="Model's confidence in the answer, between 0 (exclusive) and 1 (inclusive).",
    )
