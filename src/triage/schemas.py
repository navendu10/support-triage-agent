"""The structured output the classify node asks the model for.

The allowed values are built from data/kb/ at import time, so adding or
removing an article automatically changes what the model may answer.
`Literal[...]` becomes an "enum" in the JSON schema sent to Gemini, so the
model can only pick one of these exact strings.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

from triage import kb

OTHER = "OTHER"  # for messages unrelated to an online store

CATEGORIES: tuple[str, ...] = kb.categories() + (OTHER,)
INTENTS: tuple[str, ...] = kb.intents()

# Literal[("A", "B")] is the same as Literal["A", "B"]: built from a tuple at runtime.
CategoryLiteral = Literal[CATEGORIES]
IntentLiteral = Literal[INTENTS]


class Classification(BaseModel):
    """How to triage one customer message."""

    category: CategoryLiteral = Field(
        description="The message's category, or OTHER if it is unrelated to an online store.")
    intent: Optional[IntentLiteral] = Field(
        default=None,
        description="The single best-matching intent, or null if none fits (e.g. category OTHER).")
    reason: str = Field(description="One short sentence explaining the choice.")
    # Read by risk_check. Asked for in the same call, so it costs no extra model call.
    # The default keeps older code and test fakes that don't set it working.
    angry: bool = Field(default=False,
                        description="True only if the customer is very angry or abusive.")


class JudgeVerdict(BaseModel):
    """The LLM judge's grades for one reply (evals/run_eval.py). Two separate yes/no scores."""

    grounded: bool = Field(
        description="True if every factual claim in the reply is supported by the articles.")
    grounded_reason: str = Field(description="One sentence explaining the grounded score.")
    uses_customer_details: bool = Field(
        description="True if the reply uses details the customer already gave instead of "
                    "asking for them again.")
    uses_customer_details_reason: str = Field(
        description="One sentence explaining the uses_customer_details score.")
