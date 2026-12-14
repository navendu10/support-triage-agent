"""Answer a customer message from the knowledge base (retrieve, then one LLM call)."""

from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable

from triage.config import get_chat_model
from triage.retriever import get_retriever

PROMPT = ChatPromptTemplate.from_messages([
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


def format_context(docs) -> str:
    """Join retrieved chunks, labelled with their source file."""
    return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in docs)


# @traceable makes this function the parent run in LangSmith. Without it, the
# retriever search and the model call each appear as a separate trace; with it,
# one ask = one "ask" trace with both nested inside, so it is easier to read and
# counts as one trace against the free monthly quota.
@traceable(name="ask")
def answer(message: str, retriever=None, model=None) -> dict:
    """Return {"answer": str, "sources": [article file names]}.

    retriever and model can be passed in (e.g. fakes in tests); by default
    they come from retriever.py and config.py.
    """
    retriever = retriever or get_retriever(k=3)
    model = model or get_chat_model()

    docs = retriever.invoke(message)
    reply = model.invoke(PROMPT.format_messages(context=format_context(docs), message=message))

    # Unique file names, keeping retrieval order.
    sources = list(dict.fromkeys(d.metadata["source"] for d in docs))
    # .text joins the text parts (Gemini 3.x returns a list of content blocks).
    return {"answer": reply.text, "sources": sources}
