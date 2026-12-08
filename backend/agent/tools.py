"""Tools the agent can call.

Each tool's docstring is what the model reads to decide when to use it, so the
descriptions say what goes in and what comes out.
"""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd
from langchain_core.tools import tool

from backend.financial_analysis.cleaning import clean_dataset
from backend.financial_analysis.data_loader import load_creditcard
from backend.financial_analysis.errors import FinancialAnalysisError
from backend.financial_analysis.ratios import compute_ratios
from backend.ml_models.model_config import MODEL_PATH
from backend.ml_models.predict import load_bundle, predict_transactions
from backend.rag.answer import answer_question
from backend.rag.embeddings import SentenceTransformerEmbedder
from backend.rag.ingest import get_index
from backend.services.llm_client import generate_text


@tool
def financial_calculator(statement_json: str) -> str:
    """Calculate financial ratios from statement figures.

    Input: a JSON object of figures, for example
    {"revenue": 500, "net_income": 50, "total_assets": 1000}.
    Known keys: revenue, gross_profit, net_income, current_assets,
    current_liabilities, total_assets, total_liabilities, shareholders_equity.
    Output: each ratio with its value and unit, or a note if it cannot be calculated.
    """
    try:
        items = json.loads(statement_json)
    except json.JSONDecodeError as exc:
        return f"Input must be valid JSON: {exc}"
    if not isinstance(items, dict):
        return "Input must be a JSON object of figures."
    try:
        results = compute_ratios(items)
    except FinancialAnalysisError as exc:
        return f"Could not calculate ratios: {exc}"

    lines = []
    for r in results.values():
        value = "not calculable" if r["value"] is None else f"{r['value']} {r['unit']}"
        note = f" ({r['note']})" if r["note"] else ""
        lines.append(f"{r['label']}: {value}{note}")
    return "\n".join(lines)


@lru_cache(maxsize=1)
def _cleaned_data() -> pd.DataFrame:
    """Load and clean the dataset once, then keep it in memory."""
    cleaned, _ = clean_dataset(load_creditcard())
    return cleaned


@lru_cache(maxsize=1)
def _model_bundle() -> dict:
    return load_bundle(MODEL_PATH)


@tool
def fraud_risk_check(transaction_row: int) -> str:
    """Score one credit card transaction for potential suspicion.

    Input: the transaction's row number in the cleaned dataset, from 0 to 283725.
    Output: a risk score, a review level, and the features that look most unusual.
    Results mean 'potentially suspicious, requires review'. They are never proof of fraud.
    """
    try:
        df = _cleaned_data()
    except FileNotFoundError as exc:
        return f"Fraud check is not available: {exc}"

    if not 0 <= transaction_row < len(df):
        return f"Row {transaction_row} is out of range. Use a number from 0 to {len(df) - 1}."

    try:
        bundle = _model_bundle()
    except FileNotFoundError as exc:
        return f"Fraud check is not available: {exc}"

    row = df.drop(columns=["Class"]).iloc[[transaction_row]]
    result = predict_transactions(row, bundle=bundle)[0]

    lines = [
        f"Risk score {result['risk_score']} (level: {result['risk_level']}). {result['message']}",
        "Most unusual features:",
    ]
    for item in result["explanation"]:
        lines.append(
            f"  {item['feature']}: value {item['value']}, "
            f"typical legitimate {item['typical_legitimate_value']}, z = {item['z_score']}"
        )
    return "\n".join(lines)


@lru_cache(maxsize=1)
def _report_index():
    """Load the annual report index once. The first call builds it if it isn't saved yet."""
    embedder = SentenceTransformerEmbedder()
    return embedder, get_index(embedder)


@tool
def annual_report_search(question: str) -> str:
    """Answer a question about the loaded annual report (Infosys Integrated Annual Report 2025-26).

    Use for facts the report states, such as employee numbers, customers, business
    segments, policies, governance, or financial disclosures. Input: the question in
    plain English. Output: an answer with [PDF page N] citations, plus a warning if a
    figure does not appear on the page the answer cites.
    """
    try:
        embedder, store = _report_index()
    except FileNotFoundError as exc:
        return f"Report search is not available: {exc}"

    result = answer_question(question, store, embedder, generate_text)
    lines = [result.answer]
    if result.unsupported_figures:
        lines.append("")
        lines.append("Figure check: these figures do not appear on the page the answer cites:")
        for problem in result.unsupported_figures:
            pages = ", ".join(str(p) for p in problem["cited_pages"])
            lines.append(f"  {', '.join(problem['figures'])} cited to PDF page {pages}")
    return "\n".join(lines)


TOOLS = [financial_calculator, fraud_risk_check, annual_report_search]