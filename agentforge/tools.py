
import ast
import operator
import re
from urllib.parse import urlparse

import pandas as pd


_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

_ALLOWED_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str):
    """Evaluate arithmetic expressions without eval or exec."""
    if len(expression) > 120:
        raise ValueError("Expression is too long.")

    tree = ast.parse(expression, mode="eval")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)

        if isinstance(node, ast.Constant) and isinstance(
            node.value, (int, float)
        ):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left, right = visit(node.left), visit(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 8:
                raise ValueError("Exponent is too large.")

            result = _ALLOWED_BINOPS[type(node.op)](left, right)

            if abs(result) > 1e100:
                raise ValueError("Result is too large.")

            return result

        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            return _ALLOWED_UNARY[type(node.op)](visit(node.operand))

        raise ValueError("Only basic arithmetic is allowed.")

    return visit(tree)


def _normalise_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _find_identifier_columns(df):
    identifiers = []

    for col in df.columns:
        name = _normalise_name(col)

        if (
            name in {"id", "index", "customerid", "userid", "recordid"}
            or name.endswith("id")
        ):
            identifiers.append(col)

    return identifiers


def _validate_emails(series):
    pattern = re.compile(
        r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
    )

    values = series.dropna().astype(str).str.strip()
    values = values[values != ""]

    invalid_mask = ~values.apply(
        lambda value: bool(pattern.fullmatch(value))
    )

    invalid = values[invalid_mask]
    duplicate_mask = values.str.lower().duplicated(keep="first")

    return {
        "checked": int(len(values)),
        "invalid_count": int(invalid_mask.sum()),
        "invalid_examples": invalid.head(5).tolist(),
        "duplicate_count": int(duplicate_mask.sum()),
    }, set(invalid.index), set(values.index[duplicate_mask])


def _validate_urls(series):
    values = series.dropna().astype(str).str.strip()
    values = values[values != ""]

    def is_valid_url(value):
        try:
            parsed = urlparse(value)
            hostname = parsed.hostname

            return (
                parsed.scheme.lower() in {"http", "https"}
                and bool(hostname)
                and "." in hostname
            )
        except Exception:
            return False

    invalid_mask = ~values.apply(is_valid_url)

    return {
        "checked": int(len(values)),
        "invalid_count": int(invalid_mask.sum()),
        "invalid_examples": values[invalid_mask].head(5).tolist(),
    }, set(values.index[invalid_mask])


def _validate_dates(df):
    results = {}
    affected_rows = set()

    for col in df.columns:
        name = str(col).lower()

        if not any(word in name for word in [
            "date", "timestamp", "created", "updated"
        ]):
            continue

        values = df[col].dropna().astype(str).str.strip()
        values = values[values != ""]

        if values.empty:
            continue

        parsed = pd.to_datetime(values, errors="coerce")
        invalid = parsed.isna()

        affected_rows.update(values.index[invalid])

        results[str(col)] = {
            "checked": int(len(values)),
            "valid_count": int(parsed.notna().sum()),
            "invalid_count": int(invalid.sum()),
            "invalid_examples": values[invalid].head(5).tolist(),
            "earliest": (
                str(parsed.min()) if parsed.notna().any() else None
            ),
            "latest": (
                str(parsed.max()) if parsed.notna().any() else None
            ),
        }

    return results, affected_rows


def _validate_phones(series):
    values = series.dropna().astype(str).str.strip()
    values = values[values != ""]

    def is_valid_phone(value):
        # Remove common extension suffixes before counting digits.
        value = re.sub(
            r"(?:ext\.?|extension|x|#)\s*\d+$",
            "",
            value,
            flags=re.IGNORECASE
        )

        digits = re.sub(r"\D", "", value)

        # Basic international number length check.
        return 7 <= len(digits) <= 15

    invalid_mask = ~values.apply(is_valid_phone)

    return {
        "checked": int(len(values)),
        "invalid_count": int(invalid_mask.sum()),
        "invalid_examples": values[invalid_mask].head(5).tolist(),
    }, set(values.index[invalid_mask])


def analyze_csv(file_path: str):
    df = pd.read_csv(file_path)

    if df.empty:
        return {
            "rows": 0,
            "column_count": len(df.columns),
            "columns": list(df.columns),
            "message": "The CSV has no data rows.",
            "quality_score": 100,
        }

    rows = len(df)

    # 1. Classify columns without counting IDs as features.
    identifier_cols = _find_identifier_columns(df)

    numeric_cols = [
        col for col in df.select_dtypes(include="number").columns
        if col not in identifier_cols
    ]

    categorical_cols = [
        col for col in df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns
        if col not in identifier_cols
    ]

    analysis_numeric = df[numeric_cols]

    # 2. Missing values and duplicate rows.
    missing = df.isna().sum()
    missing_count = int(missing.sum())

    missing_rows = set(df.index[df.isna().any(axis=1)])

    duplicate_mask = df.duplicated(keep="first")
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_row_indices = set(df.index[duplicate_mask])

    # Keep a union of affected records for quality scoring.
    affected_rows = set(missing_rows)
    affected_rows.update(duplicate_row_indices)

    # 3. Numerical summaries.
    numeric_summary = (
        analysis_numeric.describe().round(3).to_dict()
        if not analysis_numeric.empty else {}
    )

    # 4. Categorical summaries.
    categorical_summary = {}

    for col in categorical_cols:
        categorical_summary[str(col)] = {
            "unique_values": int(df[col].nunique()),
            "top_values": {
                str(k): int(v)
                for k, v in df[col].value_counts().head(5).items()
            },
        }

    # 5. Outlier detection using IQR.
    outliers = {}

    for col in numeric_cols:
        values = analysis_numeric[col].dropna()

        if values.empty:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        mask = (values < lower) | (values > upper)

        outliers[str(col)] = int(mask.sum())
        affected_rows.update(values.index[mask])

    # 6. Email validation.
    email_results = {}
    email_cols = [
        col for col in df.columns
        if "email" in str(col).lower()
    ]

    for col in email_cols:
        result, invalid_rows, duplicate_email_rows = _validate_emails(
            df[col]
        )

        email_results[str(col)] = result
        affected_rows.update(invalid_rows)
        affected_rows.update(duplicate_email_rows)

    # 7. URL validation.
    url_results = {}
    url_cols = [
        col for col in df.columns
        if any(word in str(col).lower()
               for word in ["website", "url", "link"])
    ]

    for col in url_cols:
        result, invalid_rows = _validate_urls(df[col])

        url_results[str(col)] = result
        affected_rows.update(invalid_rows)

    # 8. Date validation.
    date_results, invalid_date_rows = _validate_dates(df)
    affected_rows.update(invalid_date_rows)

    # 9. Phone validation.
    phone_results = {}
    phone_cols = [
        col for col in df.columns
        if any(word in str(col).lower()
               for word in ["phone", "mobile", "telephone", "contact"])
    ]

    for col in phone_cols:
        result, invalid_phone_rows = _validate_phones(df[col])

        phone_results[str(col)] = result
        affected_rows.update(invalid_phone_rows)

    # 10. Identifier validation.
    identifier_results = {}

    for col in identifier_cols:
        values = df[col].dropna().astype(str).str.strip()
        values = values[values != ""]

        duplicate_mask = values.duplicated(keep="first")

        identifier_results[str(col)] = {
            "checked": int(len(values)),
            "unique_values": int(values.nunique()),
            "duplicate_count": int(duplicate_mask.sum()),
        }

        affected_rows.update(values.index[duplicate_mask])

    # 11. Correlations.
    correlations = {}

    if len(numeric_cols) >= 2:
        correlations = analysis_numeric.corr().round(3).to_dict()

    # 12. Quality score: each affected record is counted only once.
    affected_record_count = len(affected_rows)

    quality_score = round(
        100 * (1 - affected_record_count / rows), 2
    )

    quality_score = max(0, min(100, quality_score))

    # 13. Findings.
    findings = [
        f"The dataset contains {rows} records and {len(df.columns)} columns.",
        f"It contains {len(numeric_cols)} numerical features, "
        f"{len(categorical_cols)} categorical features and "
        f"{len(identifier_cols)} identifier columns.",
        f"There are {missing_count} missing values.",
        f"There are {duplicate_rows} duplicate rows.",
        f"{affected_record_count} unique records have at least one detected issue.",
    ]

    for col, result in email_results.items():
        findings.append(
            f"{col}: {result['invalid_count']} invalid emails and "
            f"{result['duplicate_count']} duplicate emails."
        )

    for col, result in url_results.items():
        findings.append(
            f"{col}: {result['invalid_count']} invalid URLs."
        )

    for col, result in phone_results.items():
        findings.append(
            f"{col}: {result['invalid_count']} invalid phone numbers."
        )

    for col, result in date_results.items():
        findings.append(
            f"{col}: {result['invalid_count']} invalid dates."
        )

    for col, result in identifier_results.items():
        findings.append(
            f"{col}: {result['duplicate_count']} duplicate identifiers."
        )

    for col, count in outliers.items():
        if count:
            findings.append(
                f"{col}: {count} potential numerical outliers."
            )

    # 14. Recommendations.
    recommendations = []

    if missing_count:
        recommendations.append("Investigate and handle missing values.")

    if duplicate_rows:
        recommendations.append("Review and remove duplicate records.")

    if any(r["invalid_count"] for r in email_results.values()):
        recommendations.append("Correct invalid email addresses.")

    if any(r["duplicate_count"] for r in email_results.values()):
        recommendations.append("Investigate duplicate email addresses.")

    if any(r["invalid_count"] for r in url_results.values()):
        recommendations.append("Correct invalid website URLs.")

    if any(r["invalid_count"] for r in phone_results.values()):
        recommendations.append("Review and correct invalid phone numbers.")

    if any(r["invalid_count"] for r in date_results.values()):
        recommendations.append("Review invalid date entries.")

    if any(r["duplicate_count"] for r in identifier_results.values()):
        recommendations.append("Investigate duplicate record identifiers.")

    if any(v > 0 for v in outliers.values()):
        recommendations.append(
            "Investigate numerical outliers before removing them."
        )

    if not recommendations:
        recommendations.append(
            "No major issues detected by the current validation checks."
        )

    quality_issues = []

    if missing_count:
        quality_issues.append(f"{missing_count} missing values found.")

    if duplicate_rows:
        quality_issues.append(f"{duplicate_rows} duplicate rows found.")

    if not quality_issues:
        quality_issues.append("No missing values or duplicate rows found.")

    return {
        "rows": int(rows),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),

        "column_types": {
            "numeric_count": len(numeric_cols),
            "categorical_count": len(categorical_cols),
            "identifier_count": len(identifier_cols),
            "numeric_columns": list(numeric_cols),
            "categorical_columns": list(categorical_cols),
            "identifier_columns": list(identifier_cols),
        },

        "missing_values": {
            str(k): int(v) for k, v in missing.items()
        },
        "total_missing_values": missing_count,
        "duplicate_rows": duplicate_rows,

        "email_validation": email_results,
        "url_validation": url_results,
        "phone_validation": phone_results,
        "date_validation": date_results,
        "identifier_validation": identifier_results,

        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "potential_outliers": outliers,
        "correlations": correlations,

        "quality_score": quality_score,
        "affected_records": affected_record_count,
        "quality_score_note": (
            "Percentage of records without detected issues. "
            "Each affected record is counted once, even if it has "
            "multiple issues. This is a heuristic, not a certified "
            "measure of dataset quality."
        ),

        "quality_issues": quality_issues,
        "key_findings": findings,
        "recommended_analysis": recommendations,
    }


def search_documents(query: str, retriever):
    if retriever is None:
        return {
            "matches": [],
            "message": "Upload TXT, MD or PDF documents first."
        }

    return {"matches": retriever.search(query, top_k=4)}


class ToolRegistry:
    def __init__(self, csv_path=None, retriever=None):
        self.csv_path = csv_path
        self.retriever = retriever

    def execute(self, tool_name, arguments):
        if tool_name == "calculator":
            return {
                "result": safe_calculate(
                    str(arguments.get("expression", ""))
                )
            }

        if tool_name == "csv_analyzer":
            if not self.csv_path:
                raise ValueError(
                    "Upload a CSV file before requesting CSV analysis."
                )

            return analyze_csv(self.csv_path)

        if tool_name == "document_search":
            return search_documents(
                str(arguments.get("query", "")),
                self.retriever
            )

        raise ValueError(f"Tool is not allow-listed: {tool_name}")
