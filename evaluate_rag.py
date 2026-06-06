"""
Reusable RAG evaluation pipeline.

Runs the existing application RAG flow, evaluates it with RAGAS, and logs the
evaluation run to Langfuse when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are
configured.
"""
import argparse
import json
import os
from datetime import datetime, timezone
from urllib.parse import urlparse

try:
    from langfuse import Langfuse
except ImportError:
    Langfuse = None


BASE_DIR = os.path.dirname(__file__)
EVAL_DATA_PATH = os.path.join(BASE_DIR, "evaluation_data.json")
DEFAULT_RESULTS_PATH = os.path.join(BASE_DIR, "rag_evaluation_results.json")


def get_langfuse_client():
    """Return a Langfuse client only when tracing is configured."""
    if Langfuse is None:
        return None

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")

    if not public_key or not secret_key:
        return None

    try:
        return Langfuse(public_key=public_key, secret_key=secret_key)
    except Exception as exc:
        print(f"Langfuse initialization skipped: {exc}")
        return None


def get_rag_response(question):
    """Wrapper around the existing RAG pipeline; retrieval logic stays in web_app."""
    from web_app import get_rag_answer

    return get_rag_answer(question)


def load_eval_data(path=EVAL_DATA_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_dataset(eval_data):
    from datasets import Dataset

    records = []

    for item in eval_data:
        answer, contexts = get_rag_response(item["question"])
        records.append(
            {
                "user_input": item["question"],
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": item["ground_truth"],
            }
        )

    return Dataset.from_list(records)


def score_value(results, metric_name):
    """Handle RAGAS result objects across minor version differences."""
    value = results[metric_name]
    # If value is a list/tuple (e.g., [0.87]) take a sensible scalar.
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            raise ValueError(f"Empty iterable for metric {metric_name}")
        # If single-element list, return that element. If multiple, return the mean.
        if len(value) == 1:
            return float(value[0])
        return float(sum(value) / len(value))

    # If it's a numpy scalar or similar with .item(), use that.
    if hasattr(value, "item"):
        try:
            return float(value.item())
        except Exception:
            pass

    # Fallback: try direct conversion, letting exceptions bubble up for unexpected types.
    return float(value)


def log_scores_to_langfuse(langfuse, scores):
    if not langfuse:
        return

    try:
        trace = langfuse.trace(
            name="rag_evaluation",
            input={"dataset": os.path.basename(EVAL_DATA_PATH)},
            output=scores,
        )

        for name, value in scores.items():
            trace.score(name=name, value=value)

        if hasattr(langfuse, "flush"):
            langfuse.flush()
    except Exception as exc:
        print(f"Langfuse evaluation logging skipped: {exc}")


def save_results(path, scores):
    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "scores": scores,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def get_ragas_models():
    """Use Azure OpenAI for RAGAS evaluator LLM and embeddings."""
    from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from web_app import API_VERSION, DEPLOYMENT, OPENAI_ENDPOINT, OPENAI_KEY

    embedding_deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

    if not embedding_deployment:
        raise RuntimeError(
            "RAGAS answer_relevancy requires an Azure OpenAI embedding deployment. "
            "Set AZURE_OPENAI_EMBEDDING_DEPLOYMENT to your embedding deployment name."
        )

    # Validate AZURE_OPENAI_ENDPOINT: users should pass the base host
    # (e.g. https://<resource>.openai.azure.com) not a full deployment URL
    def validate_endpoint(endpoint: str):
        if not endpoint:
            raise RuntimeError(
                "AZURE_OPENAI_ENDPOINT is not set. Set it to the base host, e.g. "
                "https://<your-resource>.openai.azure.com"
            )
        parsed = urlparse(endpoint)
        if not parsed.scheme or not parsed.netloc:
            raise RuntimeError(
                "AZURE_OPENAI_ENDPOINT must be a valid URL (https://<your-resource>.openai.azure.com)"
            )
        if parsed.path and parsed.path not in ("", "/"):
            raise RuntimeError(
                "AZURE_OPENAI_ENDPOINT should be the base host without path or query. "
                "For example: https://<your-resource>.openai.azure.com. "
                "Set the deployment name in AZURE_OPENAI_EMBEDDING_DEPLOYMENT instead."
            )
        if parsed.query:
            raise RuntimeError(
                "AZURE_OPENAI_ENDPOINT must not include a query string. Use the base host URL."
            )

    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", OPENAI_ENDPOINT)
    validate_endpoint(endpoint)

    llm = AzureChatOpenAI(
        azure_endpoint=endpoint,
        api_key=os.getenv("AZURE_OPENAI_API_KEY", OPENAI_KEY),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", API_VERSION),
        azure_deployment=os.getenv("AZURE_OPENAI_EVAL_DEPLOYMENT", DEPLOYMENT),
        temperature=0,
    )

    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=endpoint,
        api_key=os.getenv("AZURE_OPENAI_API_KEY", OPENAI_KEY),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", API_VERSION),
        azure_deployment=embedding_deployment,
    )

    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(embeddings)


def run_evaluation(write_json=False, output_path=DEFAULT_RESULTS_PATH):
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    eval_data = load_eval_data()
    dataset = build_dataset(eval_data)
    llm, embeddings = get_ragas_models()

    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings,
    )

    scores = {
        "faithfulness": score_value(results, "faithfulness"),
        "answer_relevancy": score_value(results, "answer_relevancy"),
        "context_precision": score_value(results, "context_precision"),
    }

    log_scores_to_langfuse(get_langfuse_client(), scores)

    if write_json:
        save_results(output_path, scores)

    return scores


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline with RAGAS.")
    parser.add_argument(
        "--write-json",
        action="store_true",
        help="Write aggregate evaluation scores to rag_evaluation_results.json.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_RESULTS_PATH,
        help="Path for JSON output when --write-json is used.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    scores = run_evaluation(write_json=args.write_json, output_path=args.output)

    print("\nRAG Evaluation Results:\n")
    print(f"* Faithfulness: {scores['faithfulness']:.2f}")
    print(f"* Answer Relevancy: {scores['answer_relevancy']:.2f}")
    print(f"* Context Precision: {scores['context_precision']:.2f}")


if __name__ == "__main__":
    main()
