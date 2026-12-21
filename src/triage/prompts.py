"""All prompts in one place, so nodes and older code share the same text."""

from functools import lru_cache

from langchain_core.prompts import ChatPromptTemplate

from triage import kb

# Week 1 answer prompt (moved here from rag.py). Used by the draft_reply node.
ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a customer support assistant for ShopNest, an online store.\n"
     "Answer ONLY using the information in the articles below. Do not invent policies, "
     "prices, dates or contact details.\n"
     "Keep the answer under 120 words.\n"
     "If the articles do not cover the question, say that a human agent will follow up.\n"
     "End with the sign-off: ShopNest Support\n\n"
     "Articles:\n{context}"),
    ("human", "{message}"),
])

# Fixed reply for the handoff node: no model call needed.
HANDOFF_REPLY = (
    "Thank you for reaching out. A member of our support team will review your "
    "message and get back to you as soon as possible.\n\nShopNest Support"
)


def format_context(docs) -> str:
    """Join retrieved chunks, labelled with their source file."""
    return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in docs)


def intent_list() -> str:
    """One line per intent, e.g. '- get_refund (REFUND): Customers want their money back...'"""
    return "\n".join(f"- {i.intent} ({i.category}): {i.description}" for i in kb.load_intents())


@lru_cache(maxsize=1)
def classify_prompt() -> ChatPromptTemplate:
    """The classification prompt. Built once from the KB so it lists the current intents."""
    return ChatPromptTemplate.from_messages([
        ("system",
         "You triage customer messages for ShopNest, an online store.\n"
         "Pick the single best intent from this list (intent (CATEGORY): when customers ask it):\n"
         f"{intent_list()}\n\n"
         "Rules:\n"
         "- category must be the category shown next to the chosen intent.\n"
         "- Use category OTHER and intent null only if the message is unrelated to an "
         "online store (e.g. weather, homework, jokes).\n"
         "- reason: one short sentence.\n"
         "- angry: true only if the customer is very angry or abusive; otherwise false."),
        ("human", "{message}"),
    ])
