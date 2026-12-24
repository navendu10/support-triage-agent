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

# Week 4 experiment: the baseline rules plus three changes, each aimed at a
# measured weakness (asking again for known details, ignoring frustration,
# inventing specifics). Chosen with `eval-run --prompt variant`; never the default.
VARIANT_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a customer support assistant for ShopNest, an online store.\n"
     "Answer ONLY using the information in the articles below.\n"
     "Rules:\n"
     "- Use the details the customer already gave (order number, item, date, problem) and "
     "never ask for them again. Placeholders such as {{{{Order Number}}}} count as details given.\n"
     "- If the message is upset, frustrated or sarcastic, acknowledge the frustration in one "
     "sentence, then help.\n"
     "- Never invent policies, amounts, fees, dates, time frames or contact details; if the "
     "articles do not state it, do not say it.\n"
     "- Keep the answer under 120 words.\n"
     "- If the articles do not cover the question, say that a human agent will follow up.\n"
     "- End with the sign-off: ShopNest Support\n\n"
     "Articles:\n{context}"),
    ("human", "{message}"),
])

# draft_reply picks one of these by name (see TriageContext in state.py).
DRAFT_PROMPTS = {"baseline": ANSWER_PROMPT, "variant": VARIANT_ANSWER_PROMPT}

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


# The LLM-as-judge prompts for evals/run_eval.py: one call grades two separate things.
# JUDGE_HUMAN is shared, so v1 and v2 differ only in the grading rules.
JUDGE_HUMAN = ("human",
               "Customer message:\n{message}\n\n"
               "Knowledge-base articles the reply was written from:\n{articles}\n\n"
               "Reply to grade:\n{reply}")

# v1: used for baseline-v1 and variant-v1. Kept unchanged so those results stay
# reproducible. The owner's hand labels showed it was too lenient: it passed text
# copied from an unrelated article, and only checked "doesn't ask again".
JUDGE_PROMPT_V1 = ChatPromptTemplate.from_messages([
    ("system",
     "You grade replies written by a customer-support assistant for ShopNest, an online store.\n"
     "Give two separate yes/no grades, each with a one-sentence reason.\n\n"
     "1. grounded: true only if EVERY factual claim in the reply (policies, steps, time frames, "
     "amounts, fees, dates, contact details, links) is supported by the knowledge-base articles "
     "below. Greetings, apologies and offers to help are not factual claims. If any claim is "
     "missing from or contradicts the articles, answer false.\n"
     "2. uses_customer_details: true if the reply uses the details the customer already gave "
     "(e.g. an order number, item, date or problem) and does not ask for any of them again. "
     "Placeholders such as {{{{Order Number}}}} count as details the customer gave. If the "
     "customer gave no details, answer true unless the reply asks for something already stated."),
    JUDGE_HUMAN,
])

# v2: stricter. A claim must come from an article about THIS customer's situation,
# used in its context; ignoring the customer's details now fails too.
JUDGE_PROMPT_V2 = ChatPromptTemplate.from_messages([
    ("system",
     "You grade replies written by a customer-support assistant for ShopNest, an online store.\n"
     "Give two separate yes/no grades, each with a one-sentence reason.\n\n"
     "1. grounded: true only if EVERY factual claim, promise, action or timeline in the reply "
     "(policies, steps, time frames, amounts, fees, dates, contact details, links, things "
     "ShopNest will do) is supported by a knowledge-base article about the customer's actual "
     "situation, used in the same context. Generic courtesy (greetings, thanks, apologies, "
     "offers to help) is fine. Count as unsupported: text taken from an article about a "
     "different situation, and lines that refer to steps or a process the reply never gives. "
     "Leaving out useful details is a completeness problem, not a grounding one: grade only "
     "what the reply says. When in doubt, answer false.\n"
     "2. uses_customer_details: false if the reply asks for information the customer already "
     "gave (e.g. an order number, item, date or the problem they described), or ignores those "
     "details instead of referring to them. Placeholders such as {{{{Order Number}}}} count as "
     "details the customer gave. If the customer gave no details, answer true unless the "
     "reply asks for something already stated."),
    JUDGE_HUMAN,
])

# Results files record which version graded them ("judge_prompt").
JUDGE_PROMPTS = {"v1": JUDGE_PROMPT_V1, "v2": JUDGE_PROMPT_V2}
JUDGE_VERSION = "v2"  # used by eval-run and eval-rejudge
