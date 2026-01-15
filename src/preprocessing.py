import re
from typing import Dict, Iterable, Optional

import pandas as pd

from . import config

_COLUMN_RENAME_MAP: Dict[str, str] = {
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "narrative",
    "Company": "company",
    "State": "state",
    "Submitted via": "submitted_via",
    "Date sent to company": "date_sent_to_company",
    "Company response to consumer": "company_response",
    "Timely response?": "timely_response",
    "Complaint ID": "complaint_id",
}

_MIN_NARRATIVE_CHARS = 1
_MIN_NARRATIVE_WORDS = 5
_DEFAULT_FILL_VALUE = "Unknown"


def map_product_category(product: object) -> Optional[str]:
    """Map CFPB product strings to the project's canonical product categories.

    Returns None if the product is outside the project's scope.
    """
    if not isinstance(product, str):
        return None

    value = product.strip().lower()
    if not value:
        return None

    if "credit card" in value:
        return "Credit Cards"
    if "personal loan" in value or "consumer loan" in value:
        return "Personal Loans"
    if "checking" in value or "savings" in value:
        return "Savings Accounts"
    if "money transfer" in value or "money service" in value or "virtual currency" in value:
        return "Money Transfers"

    return None


_BOILERPLATE_PATTERNS = [
    r"\bi am writing to file a complaint\b",
    r"\bi am filing a complaint\b",
    r"\bthis is a complaint\b",
]


def clean_narrative(text: object) -> str:
    if not isinstance(text, str):
        return ""

    value = _normalize_whitespace(text)
    value = value.lower()

    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", " ", value)
    for pattern in _BOILERPLATE_PATTERNS:
        value = re.sub(pattern, " ", value)

    value = re.sub(r"[^a-z0-9\s\.,;:!\?\-\(\)\$]", " ", value)
    value = _normalize_whitespace(value)
    return value


def load_raw_complaints(path: Optional[str] = None, columns: Optional[Iterable[str]] = None) -> pd.DataFrame:
    data_path = config.RAW_DATA_PATH if path is None else path
    usecols = columns if columns is not None else _COLUMN_RENAME_MAP.keys()
    df = pd.read_csv(data_path, usecols=usecols, dtype=str)
    df = df.rename(columns=_COLUMN_RENAME_MAP)
    return df


def _normalize_whitespace(value: str) -> str:
    if not isinstance(value, str):
        return ""
    value = value.replace("\r", "\n")
    value = re.sub(r"\n{3,}", "\n\n", value)
    value = re.sub(r"[ \t]{2,}", " ", value)
    value = re.sub(r"\n +", "\n", value)
    return value.strip()


def _fill_missing(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for column in columns:
        if column in df.columns:
            df.loc[:, column] = df[column].fillna(_DEFAULT_FILL_VALUE)
            df.loc[:, column] = df[column].replace("", _DEFAULT_FILL_VALUE)
    return df


def _build_document_text(row: pd.Series) -> str:
    sections = [
        f"Product: {row.get('product', _DEFAULT_FILL_VALUE)}",
    ]

    sub_product = row.get("sub_product")
    if pd.notna(sub_product) and str(sub_product).strip() and sub_product != _DEFAULT_FILL_VALUE:
        sections.append(f"Sub-product: {sub_product}")

    sections.extend(
        [
            f"Issue: {row.get('issue', _DEFAULT_FILL_VALUE)}",
            f"Sub-issue: {row.get('sub_issue', _DEFAULT_FILL_VALUE)}",
            f"Company: {row.get('company', _DEFAULT_FILL_VALUE)}",
            f"State: {row.get('state', _DEFAULT_FILL_VALUE)}",
        ]
    )

    narrative = row.get("narrative_clean", "")
    sections.append(f"Consumer Narrative:\n{narrative}")
    return "\n".join(section for section in sections if section).strip()


def prepare_complaints(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()

    if "complaint_id" in working.columns:
        working.loc[:, "complaint_id"] = working["complaint_id"].astype(str)

    for column in ("date_received", "date_sent_to_company"):
        if column in working.columns:
            working.loc[:, column] = pd.to_datetime(working[column], errors="coerce")

    working = _fill_missing(
        working,
        [
            "product",
            "sub_product",
            "issue",
            "sub_issue",
            "company",
            "state",
            "submitted_via",
            "company_response",
            "timely_response",
        ],
    )

    working.loc[:, "product_category"] = working["product"].apply(map_product_category)
    working = working.loc[working["product_category"].notna(), :].copy()

    working.loc[:, "narrative_clean"] = working["narrative"].apply(clean_narrative)
    mask_has_text = working["narrative_clean"].str.len() >= _MIN_NARRATIVE_CHARS
    working = working.loc[mask_has_text, :].copy()

    working.loc[:, "narrative_word_count"] = working["narrative_clean"].apply(lambda text: len(str(text).split()))
    working = working.loc[working["narrative_word_count"] >= _MIN_NARRATIVE_WORDS, :].copy()

    working = working.drop_duplicates(subset=["complaint_id"]).reset_index(drop=True)

    working.loc[:, "document_text"] = working.apply(_build_document_text, axis=1)
    working.loc[:, "word_count"] = working["document_text"].apply(lambda text: len(str(text).split()))

    if "date_received" in working.columns:
        working.loc[:, "year_month"] = working["date_received"].dt.to_period("M").astype(str)
        # Sorting is optional for downstream tasks and can be expensive/fragile on some pandas builds.
        # Keep deterministic ordering by complaint_id instead.
        if "complaint_id" in working.columns:
            working = working.sort_values("complaint_id").reset_index(drop=True)

    cols = [
        "complaint_id",
        "date_received",
        "year_month" if "year_month" in working.columns else None,
        "product",
        "product_category",
        "sub_product",
        "issue",
        "sub_issue",
        "company",
        "state",
        "submitted_via",
        "company_response",
        "timely_response",
        "narrative_clean",
        "narrative_word_count",
        "document_text",
        "word_count",
    ]
    cols = [col for col in cols if col in working.columns]
    return working[cols]


def load_and_prepare(path: Optional[str] = None) -> pd.DataFrame:
    df = load_raw_complaints(path=path)
    return prepare_complaints(df)
