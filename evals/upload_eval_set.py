"""Upload evals/eval_set.csv to the LangSmith dataset shopnest-triage-eval-v1.

Run through the CLI (no model calls):
  .venv\\Scripts\\python -m triage.cli eval-upload

Safe to run again after editing the CSV: each row's LangSmith example id is
derived from its own id (uuid5), so existing examples are updated in place and
only new rows are created. Nothing is ever duplicated.
"""

import uuid

from langsmith import Client

from evals.build_eval_set import EVAL_SET_CSV, load_eval_set, parse_labels

DATASET_NAME = "shopnest-triage-eval-v1"
DESCRIPTION = ("ShopNest support-triage evaluation set: 27 Bitext holdout messages (one per "
               "intent) plus 5 hand-written edge cases. should_escalate is labelled by hand.")
# A fixed namespace: the same row id always gives the same example id.
ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/navendu10/support-triage-agent")


def example_id(row_id: str) -> str:
    return str(uuid.uuid5(ID_NAMESPACE, f"{DATASET_NAME}/{row_id}"))


def to_examples(df) -> list[dict]:
    """One LangSmith example per CSV row. Raises ValueError if any label is missing."""
    labels = parse_labels(df)  # checked first: never upload a half-labelled set
    return [{
        "id": example_id(row.id),
        "inputs": {"message": row.message},
        "outputs": {  # the reference answers evaluators compare against
            "expected_category": row.expected_category,
            "expected_intent": row.expected_intent or None,  # "" in the CSV means no intent
            "expected_route": row.expected_route,
            "should_escalate": escalate,
        },
        "metadata": {"id": row.id, "source": row.source},
    } for row, escalate in zip(df.itertuples(), labels)]


def upload(client: Client | None = None, path=EVAL_SET_CSV) -> dict:
    """Create the dataset if needed, then create new examples and update existing ones."""
    examples = to_examples(load_eval_set(path))
    client = client or Client()
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
    else:
        dataset = client.create_dataset(DATASET_NAME, description=DESCRIPTION)

    existing = {str(e.id) for e in client.list_examples(dataset_id=dataset.id)}
    new = [e for e in examples if e["id"] not in existing]
    old = [e for e in examples if e["id"] in existing]
    if new:
        # The SDK calls reference answers "reference_outputs" when creating examples...
        client.create_examples(dataset_id=dataset.id, examples=[
            {"id": e["id"], "inputs": e["inputs"], "reference_outputs": e["outputs"],
             "metadata": e["metadata"]} for e in new])
    if old:
        # ...and "outputs" when updating them.
        client.update_examples(dataset_id=dataset.id, updates=old)
    # Examples in LangSmith that are no longer in the CSV are reported, not deleted.
    extra = existing - {e["id"] for e in examples}
    return {"dataset": DATASET_NAME, "created": len(new), "updated": len(old),
            "not_in_csv": len(extra)}


def run() -> None:
    try:
        result = upload()
    except ValueError as err:  # unlabelled rows
        raise SystemExit(f"Not uploaded. {err}")
    print(f"Dataset {result['dataset']}: {result['created']} created, {result['updated']} updated.")
    if result["not_in_csv"]:
        print(f"Note: {result['not_in_csv']} example(s) in LangSmith are not in the CSV "
              "(left unchanged; delete them in the LangSmith UI if they are stale).")
