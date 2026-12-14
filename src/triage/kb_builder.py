"""Build the knowledge base: one markdown article per intent, from the build set.

No LLM calls. Representative answers are chosen with local embeddings:
we pick the answers closest to the intent's average embedding (its "centre"),
i.e. the most typical answers. Picking the shortest ones instead tends to
select vague one-liners that leave out the actual steps.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from triage.config import get_embeddings
from triage.data import ROOT, load_build_set, load_split

KB_DIR = ROOT / "data" / "kb"
SEED = 42
N_ANSWERS = 3
N_EXAMPLES = 5  # example customer questions per article (when enabled)
SAMPLE_PER_INTENT = 200  # embed a fixed sample per intent to keep CPU time ~1 min

# ---------------------------------------------------------------------------
# Fictional store details. Store-level Bitext placeholders are replaced with
# these. Per-customer placeholders like {{Order Number}} are left unchanged,
# because they differ for every customer.
# Several placeholders mean the same thing, so they share a value.
# ---------------------------------------------------------------------------
_PHONE = "1-800-555-0142"
_HOURS = "Monday to Friday, 9am to 6pm (EST)"
_WEBSITE = "www.shopnest.example"
_LOGIN = "www.shopnest.example/login"
_RECOVERY = "www.shopnest.example/account/recover"
_EMAIL = "support@shopnest.example"
_CHAT = "live chat on our website"

STORE_DETAILS = {
    "{{Company Name}}": "ShopNest",
    "{{CompanyName}}": "ShopNest",
    "{{Company}}": "ShopNest",
    "{{Customer Support Phone Number}}": _PHONE,
    "{{Customer Support Contact Number}}": _PHONE,
    "{{Customer Support Hours}}": _HOURS,
    "{{Website URL}}": _WEBSITE,
    "{{Online Company Portal Info}}": "the ShopNest website",
    "{{Login Page URL}}": _LOGIN,
    "{{Account Recovery Page URL}}": _RECOVERY,
    "{{Password Recovery Page URL}}": _RECOVERY,
    "{{Password Recovery Page}}": _RECOVERY,
    "{{Password Reset Page URL}}": _RECOVERY,
    "{{Customer Support Email}}": _EMAIL,
    "{{Live Chat Support}}": _CHAT,
    "{{Live Chat}}": _CHAT,
    "{{Currency Symbol}}": "$",
    "{{Store Location}}": "our Springfield store",
}

# Human-readable title and a one-line "when do customers ask this" per intent.
# Written by hand (27 intents), so no LLM is needed.
INTENT_INFO = {
    "create_account": ("Creating an account", "Customers want to sign up for a new ShopNest account."),
    "delete_account": ("Deleting an account", "Customers want to close or permanently delete their account."),
    "edit_account": ("Editing account details", "Customers want to update their name, email or other profile details."),
    "recover_password": ("Recovering a password", "Customers forgot their password or cannot log in."),
    "registration_problems": ("Problems signing up", "Customers hit an error or get stuck while registering."),
    "switch_account": ("Switching account type", "Customers want to change to a different account or plan type."),
    "check_cancellation_fee": ("Cancellation fees", "Customers ask whether cancelling costs anything and how much."),
    "contact_customer_service": ("Contacting customer service", "Customers want to know how and when to reach support."),
    "contact_human_agent": ("Talking to a human agent", "Customers want to speak to a real person instead of a bot."),
    "delivery_options": ("Delivery options", "Customers ask which delivery methods and speeds are available."),
    "delivery_period": ("Delivery times", "Customers ask how long delivery takes or when their order will arrive."),
    "complaint": ("Making a complaint", "Customers are unhappy and want to file a complaint."),
    "review": ("Leaving a review or feedback", "Customers want to share feedback or review a product or service."),
    "check_invoice": ("Checking an invoice", "Customers want to view or understand an existing invoice."),
    "get_invoice": ("Getting an invoice", "Customers need a copy of an invoice sent or downloaded."),
    "cancel_order": ("Cancelling an order", "Customers want to cancel an order they placed."),
    "change_order": ("Changing an order", "Customers want to add, remove or change items in an order."),
    "place_order": ("Placing an order", "Customers need help buying something or completing checkout."),
    "track_order": ("Tracking an order", "Customers want to know where their order is."),
    "check_payment_methods": ("Payment methods", "Customers ask which payment methods are accepted."),
    "payment_issue": ("Payment problems", "Customers had a payment fail, get declined or charge incorrectly."),
    "check_refund_policy": ("Refund policy", "Customers ask about the rules for getting a refund."),
    "get_refund": ("Getting a refund", "Customers want their money back for an order."),
    "track_refund": ("Tracking a refund", "Customers want to know the status of a refund they requested."),
    "change_shipping_address": ("Changing the shipping address", "Customers want to change where an order is delivered."),
    "set_up_shipping_address": ("Adding a shipping address", "Customers want to add or save a new shipping address."),
    "newsletter_subscription": ("Newsletter subscription", "Customers want to subscribe to or unsubscribe from the newsletter."),
}

PLACEHOLDER_RE = re.compile(r"\{\{[^}]+\}\}")


def fill_store_details(text: str) -> str:
    """Replace store-level placeholders with ShopNest details."""
    for placeholder, value in STORE_DETAILS.items():
        text = text.replace(placeholder, value)
    return text


def closest_to_centre(texts: list[str], k: int) -> list[str]:
    """Return the k texts whose embeddings are closest to the group's average."""
    vectors = np.array(get_embeddings().embed_documents(texts))
    centre = vectors.mean(axis=0)
    # Vectors are unit length (see config.py), so a dot product = cosine similarity.
    scores = vectors @ centre
    best = np.argsort(-scores)[:k]
    return [texts[i] for i in best]


def sample_unique(texts: pd.Series, n: int = SAMPLE_PER_INTENT) -> list[str]:
    """Drop duplicates, then take a fixed random sample of up to n texts."""
    unique = texts.drop_duplicates()
    return unique.sample(min(n, len(unique)), random_state=SEED).tolist()


def normalise(text: str) -> str:
    """Lowercase and trim, so 'Track my order ' matches 'track my order'."""
    return text.strip().lower()


def example_candidates(instructions: pd.Series, excluded: set[str]) -> pd.Series:
    """Build-set messages that may be shown as examples.

    Skips any message whose text exactly matches (case-insensitive) a dev or
    holdout message. Otherwise the evaluation could find its own test question
    pasted into an article and score an easy, unfair hit.
    """
    keep = ~instructions.map(normalise).isin(excluded)
    candidates = instructions[keep]
    # Drop case-insensitive duplicates so the 5 examples are all different.
    return candidates[~candidates.map(normalise).duplicated()]


def render_article(category: str, intent: str, answers: list[str],
                   examples: list[str] | None = None) -> str:
    """Build the markdown text for one article."""
    title, description = INTENT_INFO.get(
        intent, (intent.replace("_", " ").capitalize(), f"Customers ask about: {intent.replace('_', ' ')}.")
    )
    lines = [
        "---",
        f"category: {category}",
        f"intent: {intent}",
        "---",
        f"# {title}",
        "",
        f"**When customers ask this:** {description}",
        "",
    ]
    if examples:
        # Real customer phrasings help retrieval: incoming messages are
        # questions, so they match questions better than answers.
        lines += ["## Example customer questions", ""]
        lines += [f"- {fill_store_details(q).strip()}" for q in examples]
        lines += [""]
    lines += ["## Representative answers"]
    for i, answer in enumerate(answers, start=1):
        lines += ["", f"### Answer {i}", "", fill_store_details(answer).strip()]
    return "\n".join(lines) + "\n"


def build_kb(with_examples: bool = False) -> list[Path]:
    """Write one article per intent into data/kb/. Returns the written paths.

    with_examples adds an "Example customer questions" section. It is off by
    default because it did not improve retrieval (see evals/results/ and the
    README); keep it for experiments.
    """
    build = load_build_set()
    # Every dev and holdout message, normalised, so examples never copy them.
    test_messages = pd.concat([load_split("dev")["instruction"], load_split("holdout")["instruction"]])
    excluded = set(test_messages.map(normalise))

    KB_DIR.mkdir(parents=True, exist_ok=True)
    for old in KB_DIR.glob("*.md"):  # start clean so removed intents disappear
        old.unlink()

    written = []
    for (category, intent), group in build.groupby(["category", "intent"]):
        answers = closest_to_centre(sample_unique(group["response"]), N_ANSWERS)
        examples = None
        if with_examples:
            candidates = example_candidates(group["instruction"], excluded)
            examples = closest_to_centre(sample_unique(candidates), N_EXAMPLES)
        path = KB_DIR / f"{category}__{intent}.md"
        path.write_text(render_article(category, intent, answers, examples), encoding="utf-8")
        written.append(path)
        print(f"  wrote {path.name}")

    print(f"\nWrote {len(written)} articles to {KB_DIR.relative_to(ROOT)}")
    report_leftover_placeholders(written)
    return written


def report_leftover_placeholders(paths: list[Path]) -> None:
    """List placeholders still in the articles, so we can see what is left."""
    found = sorted({p for path in paths for p in PLACEHOLDER_RE.findall(path.read_text(encoding="utf-8"))})
    print("Placeholders left unchanged (per-customer or rare):", ", ".join(found) or "none")
