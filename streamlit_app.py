import hmac
import io
import json
import math
import os
import re
import time
from datetime import datetime, timezone

import altair as alt
import boto3
import pandas as pd
import pypdfium2 as pdfium
import streamlit as st
from botocore.exceptions import ClientError
from collections import Counter

# ---------------------------------------------------------------------------
# 1. PAGE CONFIG & MANDATORY LOGIN GATE 
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Cloud Sustainability Analysis",
    page_icon="🌿",
    layout="wide",
)


def require_login() -> None:
    expected_user = os.environ.get("APP_USERNAME", "")
    expected_pass = os.environ.get("APP_PASSWORD", "")

    if not expected_user or not expected_pass:
        st.error(
            "App credentials are not configured. Set `APP_USERNAME` and `APP_PASSWORD` "
            "in `.env` (local) or Streamlit Cloud Secrets."
        )
        st.stop()

    if st.session_state.get("authenticated", False):
        return

    st.title("Cloud Sustainability Analysis")
    st.caption("Log in to analyze the sustainability reports.")

    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in", type="primary")

    if submitted:
        user_ok = hmac.compare_digest(username, expected_user)
        pass_ok = hmac.compare_digest(password, expected_pass)
        if user_ok and pass_ok:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Invalid username or password.")

    st.stop()


require_login()

# ---------------------------------------------------------------------------
# 2. CONSTANTS, THEME KEYWORDS & AWS PRICING TABLE 
# ---------------------------------------------------------------------------
AWS_REGION = "eu-west-1"

ALLOWED_BEDROCK_MODELS = {
    "Amazon Nova Lite (recommended)": "eu.amazon.nova-lite-v1:0",
    "Amazon Nova Micro (fastest/cheapest)": "eu.amazon.nova-micro-v1:0",
    "Mistral Ministral 3 8B": "mistral.ministral-3-8b-instruct",
    "Mistral Ministral 3 3B": "mistral.ministral-3-3b-instruct",
}

# Approximate eu-west-1 on-demand pricing (USD)
PRICE_TABLE = {
    "textract": {
        "detect_document_text_per_page": 0.0015,
    },
    "comprehend": {
        # $0.0001 per 100-character unit, minimum 3 units (300 chars) per request
        "per_unit_100_chars": 0.0001,
        "min_units": 3,
    },
    "bedrock-runtime": {
        # USD per 1,000 tokens
        "eu.amazon.nova-micro-v1:0": {"input_1k": 0.00004, "output_1k": 0.00016},
        "eu.amazon.nova-lite-v1:0": {"input_1k": 0.000069, "output_1k": 0.000276},
        "mistral.ministral-3-8b-instruct": {"input_1k": 0.00018, "output_1k": 0.00018},
        "mistral.ministral-3-3b-instruct": {"input_1k": 0.00010, "output_1k": 0.00010},
    },
    "s3": {
        "put_or_list_per_1k": 0.005,
        "get_per_1k": 0.0004,
    },
}

SECTION_THEMES = [
    "Executive Summary & Goals",
    "Carbon Footprint (Scope 1/2/3)",
    "Data Center Energy, PUE & AI",
    "Water Stewardship & Circularity",
]


RUBRIC_DIMENSIONS = [
    ("emissions_transparency", "Scope 1/2/3 Emissions Transparency"),
    ("ai_energy_pue", "AI & Data Center Energy / PUE Disclosure"),
    ("water_disclosure", "Water Usage & Water-Stress Disclosure"),
    ("circularity_waste", "Hardware Circularity & E-Waste Disclosure"),
    ("commitment_measurability", "Commitment Measurability (Baselines & Targets)"),
    ("evidence_and_candor", "Evidence of Progress & Candor on Setbacks"),
]

# ---------------------------------------------------------------------------
# 3. SESSION STATE & AWS CLIENTS 
# ---------------------------------------------------------------------------
if "aws_logs" not in st.session_state:
    st.session_state["aws_logs"] = []
if "analysis_records" not in st.session_state:
    st.session_state["analysis_records"] = []
if "synthesis_text" not in st.session_state:
    st.session_state["synthesis_text"] = ""
if "saved_aws_logs" not in st.session_state:
    st.session_state["saved_aws_logs"] = []


@st.cache_resource
def get_aws_clients():
    # boto3 automatically reads AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY from env
    return {
        "s3": boto3.client("s3", region_name=AWS_REGION),
        "textract": boto3.client("textract", region_name=AWS_REGION),
        "comprehend": boto3.client("comprehend", region_name=AWS_REGION),
        "bedrock-runtime": boto3.client("bedrock-runtime", region_name=AWS_REGION),
    }


clients = get_aws_clients()


def estimate_comprehend_cost(text: str) -> float:
    units = max(PRICE_TABLE["comprehend"]["min_units"], math.ceil(len(text) / 100))
    return units * PRICE_TABLE["comprehend"]["per_unit_100_chars"]


def estimate_bedrock_cost(model_id: str, usage: dict) -> float:
    rates = PRICE_TABLE["bedrock-runtime"][model_id]
    in_tok = usage.get("inputTokens", 0)
    out_tok = usage.get("outputTokens", 0)
    return (in_tok * rates["input_1k"] + out_tok * rates["output_1k"]) / 1000.0


def logged_aws_call(service: str, operation: str, fn, cost_fn, **kwargs):
    """Execute an AWS boto3 call, catch ClientError, and log metadata for 'Under the hood'."""
    t0 = time.perf_counter()
    timestamp = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    try:
        response = fn(**kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        request_id = response.get("ResponseMetadata", {}).get("RequestId", "N/A")
        est_cost = float(cost_fn(response, kwargs))

        st.session_state["aws_logs"].append(
            {
                "Time": timestamp,
                "Service": service,
                "Operation": operation,
                "Request ID": request_id,
                "Latency (ms)": latency_ms,
                "Est. Cost ($)": est_cost,
                "Status": "OK",
            }
        )
        return response
    except ClientError as e:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        err = e.response.get("Error", {})
        err_code = err.get("Code", "UnknownClientError")
        err_msg = err.get("Message", str(e))
        req_id = e.response.get("ResponseMetadata", {}).get("RequestId", "N/A")

        st.session_state["aws_logs"].append(
            {
                "Time": timestamp,
                "Service": service,
                "Operation": operation,
                "Request ID": req_id,
                "Latency (ms)": latency_ms,
                "Est. Cost ($)": 0.0,
                "Status": f"ERROR ({err_code})",
            }
        )
        st.error(f"AWS `{service}.{operation}` failed — Error Code: **`{err_code}`**\n\n{err_msg}")
        return None


# ---------------------------------------------------------------------------
# 4. HELPER FUNCTIONS (AUTO PAGE FINDER, PDF -> PNG, AWS PIPELINE)
# ---------------------------------------------------------------------------
def truncate_utf8(text: str, max_bytes: int = 4800) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


ENDNOTE_START_RE = re.compile(
    r"^(?:endnotes|disclaimer|forward-looking statements|certifications and recognitions)\b",
    re.IGNORECASE,
)
CITATION_LINE_RE = re.compile(r"^\d{1,3}[\.\s]+(?:\"|https?://|[A-Z])")


def build_clean_pdf_index(pdf_bytes: bytes) -> tuple[str, str, int]:
    """Strip repeating nav headers/footers and endnotes locally ($0), returning TOC + page digest."""
    doc = pdfium.PdfDocument(pdf_bytes)
    total = len(doc)
    raw_pages: list[tuple[int, list[str]]] = []
    line_doc_freq: Counter[str] = Counter()

    for idx in range(total):
        page = doc[idx]
        textpage = page.get_textpage()
        txt = textpage.get_text_bounded() or ""
        textpage.close()
        page.close()

        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        raw_pages.append((idx + 1, lines))
        for unique_ln in set(lines):
            if len(unique_ln) <= 140:
                line_doc_freq[unique_ln] += 1
    doc.close()

    # Any line appearing on >= 25% of pages (min 4) is a running header/footer/nav bar
    repeat_thresh = max(4, int(total * 0.25))
    boilerplate = {ln for ln, cnt in line_doc_freq.items() if cnt >= repeat_thresh}

    toc_chunks: list[str] = []
    digest_lines: list[str] = []

    for pnum, lines in raw_pages:
        clean_lines = [ln for ln in lines if ln not in boilerplate]
        if pnum in (2, 3, 4):
            toc_chunks.append(f"[Page {pnum}]\n" + "\n".join(clean_lines[:50]))

        if not clean_lines or len(" ".join(clean_lines).split()) < 45:
            continue

        # Skip endnote/disclaimer pages automatically
        head_block = "\n".join(clean_lines[:4])
        if ENDNOTE_START_RE.search(head_block):
            continue
        citation_ratio = sum(1 for ln in clean_lines[:25] if CITATION_LINE_RE.match(ln)) / max(
            1, min(len(clean_lines), 25)
        )
        if pnum > int(total * 0.75) and citation_ratio >= 0.25:
            continue

        snippet = " | ".join(clean_lines[:6])
        snippet = re.sub(r"\s+", " ", snippet)[:110]
        digest_lines.append(f"p.{pnum}: {snippet}")

    toc_text = "\n\n".join(toc_chunks)[:3500]
    digest_text = "\n".join(digest_lines)[:25000]
    return toc_text, digest_text, total


def bedrock_route_pages_for_pdf(provider: str, pdf_bytes: bytes) -> dict[str, dict] | None:
    """Use Bedrock Nova Micro (~$0.0002) on the cleaned TOC + page digest to select 2 pages/theme."""
    toc_text, digest_text, total_pages = build_clean_pdf_index(pdf_bytes)
    router_model = "eu.amazon.nova-micro-v1:0"

    prompt = f"""You are a sustainability research assistant indexing {provider}'s environmental sustainability report ({total_pages} pages total).

Select the 2 BEST distinct 1-indexed PDF page numbers for EACH of the 4 themes below
(ideally 1 narrative/strategy page + 1 quantitative metrics or data-table page):
1. "Executive Summary & Goals" (CSO/executive overview + headline 2030/2040 goals & annual progress scorecard)
2. "Carbon Footprint (Scope 1/2/3)" (Scope 1/2/3 GHG emissions narrative + multi-year emissions data table)
3. "Data Center Energy, PUE & AI" (cloud/data center electricity, PUE, CFE/renewable procurement, AI compute efficiency)
4. "Water Stewardship & Circularity" (data center water use/WUE/water-stress/replenishment + cloud hardware reuse/circularity/waste diversion)

STRICT RULES:
- NEVER pick cover pages, Table of Contents pages, Endnotes, Disclaimers, or unrelated HR/community/philanthropy pages.
- Every page number MUST be an integer between 1 and {total_pages}.
- Return ONLY valid JSON with this exact schema:
{{
  "Executive Summary & Goals": {{"pages": [<p1>, <p2>], "reason": "short 1-sentence reason"}},
  "Carbon Footprint (Scope 1/2/3)": {{"pages": [<p1>, <p2>], "reason": "short 1-sentence reason"}},
  "Data Center Energy, PUE & AI": {{"pages": [<p1>, <p2>], "reason": "short 1-sentence reason"}},
  "Water Stewardship & Circularity": {{"pages": [<p1>, <p2>], "reason": "short 1-sentence reason"}}
}}

TABLE OF CONTENTS (Pages 2-3):
{toc_text}

CLEANED PAGE DIGEST (headers & endnotes removed):
{digest_text}
"""
    resp = logged_aws_call(
        service="bedrock-runtime",
        operation="converse",
        fn=clients["bedrock-runtime"].converse,
        cost_fn=lambda r, kw: estimate_bedrock_cost(kw["modelId"], r.get("usage", {})),
        modelId=router_model,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 500, "temperature": 0.0},
    )
    if not resp:
        return None

    raw_out = resp["output"]["message"]["content"][0]["text"]
    try:
        routed = extract_json_object(raw_out)
        # Validate integers in range
        cleaned: dict[str, dict] = {}
        for theme in SECTION_THEMES:
            item = routed.get(theme, {})
            valid_pages = [
                int(p) for p in item.get("pages", []) if isinstance(p, (int, float)) and 1 <= int(p) <= total_pages
            ][:2]
            cleaned[theme] = {
                "pages": valid_pages or [1],
                "reason": item.get("reason", ""),
            }
        return cleaned
    except Exception as ex:
        st.error(f"Bedrock page router returned invalid JSON ({ex}).")
        return None


def balanced_comprehend_excerpt(text: str, max_bytes: int = 4800) -> str:
    """When combining multiple pages separated by '--- Page X ---', sample evenly from each page."""
    chunks = [c.strip() for c in re.split(r"--- Page \d+ ---", text) if c.strip()]
    if len(chunks) <= 1:
        return truncate_utf8(text, max_bytes)
    per_chunk = max_bytes // len(chunks)
    return "\n\n".join(truncate_utf8(c, per_chunk - 10) for c in chunks)


def render_pdf_page_to_image_bytes(pdf_bytes: bytes, page_number_1idx: int) -> bytes:
    """Render a 1-indexed PDF page to PNG/JPEG bytes (< 4.8 MB) for Textract sync API."""
    doc = pdfium.PdfDocument(pdf_bytes)
    if page_number_1idx < 1 or page_number_1idx > len(doc):
        doc.close()
        raise ValueError(f"Page {page_number_1idx} out of range (PDF has {len(doc)} pages).")

    page = doc[page_number_1idx - 1]
    pil_img = None
    for scale in (2.0, 1.5, 1.0):
        pil_img = page.render(scale=scale).to_pil()
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        data = buf.getvalue()
        if len(data) <= 4_800_000:
            page.close()
            doc.close()
            return data

    # Fallback to JPEG if PNG is unusually dense
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=85)
    page.close()
    doc.close()
    return buf.getvalue()


def run_textract_on_bytes(img_bytes: bytes) -> str | None:
    resp = logged_aws_call(
        service="textract",
        operation="detect_document_text",
        fn=clients["textract"].detect_document_text,
        cost_fn=lambda _r, _kw: PRICE_TABLE["textract"]["detect_document_text_per_page"],
        Document={"Bytes": img_bytes},
    )
    if not resp:
        return None
    lines = [b["Text"] for b in resp.get("Blocks", []) if b.get("BlockType") == "LINE"]
    return "\n".join(lines)


def run_comprehend_suite(text: str) -> dict | None:
    safe_text = balanced_comprehend_excerpt(text, 4800)
    if len(safe_text.strip()) < 20:
        st.warning("Extracted text is too short for Comprehend analysis.")
        return None

    sent = logged_aws_call(
        service="comprehend",
        operation="detect_sentiment",
        fn=clients["comprehend"].detect_sentiment,
        cost_fn=lambda _r, kw: estimate_comprehend_cost(kw["Text"]),
        Text=safe_text,
        LanguageCode="en",
    )
    ents = logged_aws_call(
        service="comprehend",
        operation="detect_entities",
        fn=clients["comprehend"].detect_entities,
        cost_fn=lambda _r, kw: estimate_comprehend_cost(kw["Text"]),
        Text=safe_text,
        LanguageCode="en",
    )
    phrases = logged_aws_call(
        service="comprehend",
        operation="detect_key_phrases",
        fn=clients["comprehend"].detect_key_phrases,
        cost_fn=lambda _r, kw: estimate_comprehend_cost(kw["Text"]),
        Text=safe_text,
        LanguageCode="en",
    )
    if not (sent and ents and phrases):
        return None

    word_count = max(1, len(safe_text.split()))
    entity_list = ents.get("Entities", [])
    qty_count = sum(1 for e in entity_list if e["Type"] == "QUANTITY")
    date_count = sum(1 for e in entity_list if e["Type"] == "DATE")
    org_count = sum(1 for e in entity_list if e["Type"] == "ORGANIZATION")

    top_phrases = [
        p["Text"]
        for p in sorted(phrases.get("KeyPhrases", []), key=lambda x: x["Score"], reverse=True)[:10]
    ]

    return {
        "word_count": word_count,
        "sentiment": sent["Sentiment"],
        "sentiment_scores": sent["SentimentScore"],
        "quantity_entities": qty_count,
        "date_entities": date_count,
        "org_entities": org_count,
        "quant_density_per_1k_words": round(((qty_count + date_count) / word_count) * 1000, 1),
        "top_key_phrases": top_phrases,
    }


def extract_json_object(raw_text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?|```", "", raw_text).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError("Model did not return a JSON object.")
    return json.loads(match.group(0))


def run_bedrock_rubric_audit(
    provider: str, section_topic: str, text: str, model_id: str
) -> dict | None:
    prompt = f"""You are an environmental disclosure auditor evaluating cloud provider sustainability reports.

Analyze the following excerpt from {provider}'s environmental sustainability report (Topic: {section_topic}).
Score each dimension strictly from 0 to 3:
- 0 = Not mentioned / absent
- 1 = High-level aspirational statement only (no concrete numbers or baselines)
- 2 = Quantitative disclosure or target, but partial scope or missing baseline/verification
- 3 = Comprehensive, measurable disclosure with specific metrics, baselines/target years, and concrete progress evidence (including setbacks if applicable)

Return ONLY valid JSON with this exact schema (no markdown, no extra text):
{{
  "scores": {{
    "emissions_transparency": 0,
    "ai_energy_pue": 0,
    "water_disclosure": 0,
    "circularity_waste": 0,
    "commitment_measurability": 0,
    "evidence_and_candor": 0
  }},
  "commitments_found": ["short bullet 1", "short bullet 2"],
  "evidence_cited": ["concrete metric/fact 1", "concrete metric/fact 2"],
  "gaps_or_limitations": ["missing detail or caveat 1"],
  "communication_style": "One concise sentence describing how the commitment is framed."
}}

Excerpt:
\"\"\"
{truncate_utf8(text, 16000)}
\"\"\"
"""
    resp = logged_aws_call(
        service="bedrock-runtime",
        operation="converse",
        fn=clients["bedrock-runtime"].converse,
        cost_fn=lambda r, kw: estimate_bedrock_cost(kw["modelId"], r.get("usage", {})),
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 900, "temperature": 0.1},
    )
    if not resp:
        return None

    raw_out = resp["output"]["message"]["content"][0]["text"]
    try:
        parsed = extract_json_object(raw_out)
        parsed["model_id"] = model_id
        return parsed
    except Exception as ex:
        st.warning(f"Could not parse strict JSON from `{model_id}` ({ex}). Showing raw output.")
        return {"raw_output": raw_out, "scores": {}, "model_id": model_id}


def run_bedrock_synthesis(records: list[dict], model_id: str) -> str | None:
    compact = [
        {
            "provider": r["provider"],
            "section": r["section"],
            "sentiment": r["comprehend"]["sentiment"],
            "positive_pct": round(r["comprehend"]["sentiment_scores"]["Positive"] * 100, 1),
            "quant_density_per_1k_words": r["comprehend"]["quant_density_per_1k_words"],
            "rubric_scores": r["bedrock"].get("scores", {}),
            "gaps": r["bedrock"].get("gaps_or_limitations", []),
        }
        for r in records
    ]
    providers_in_data = sorted({r["provider"] for r in records})
    providers_str = ", ".join(providers_in_data)
    prompt = f"""You are writing the analytical findings for a research study on:
Main Question: How consistently and comprehensively do major cloud providers disclose the environmental impacts of their infrastructure?
Supporting Question: How do they communicate their environmental sustainability commitments, how measurable are these commitments, and what evidence do they provide about their progress?

Based strictly on the structured AWS Comprehend and Bedrock audit data below, write a crisp 3-paragraph comparative synthesis contrasting {providers_str} on:
1. Consistency and comprehensiveness of infrastructure impact disclosure
2. Communication tone vs. quantitative measurability
3. Progress evidence, AI-driven emissions candor, and disclosure gaps

Data:
{json.dumps(compact, indent=2)}
"""
    resp = logged_aws_call(
        service="bedrock-runtime",
        operation="converse",
        fn=clients["bedrock-runtime"].converse,
        cost_fn=lambda r, kw: estimate_bedrock_cost(kw["modelId"], r.get("usage", {})),
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 1000, "temperature": 0.2},
    )
    if not resp:
        return None
    return resp["output"]["message"]["content"][0]["text"]


def process_single_section(
    provider: str,
    section_topic: str,
    extracted_text: str,
    pages_label: str,
    model_id: str,
    save_to_s3: bool,
    s3_bucket: str,
    s3_prefix: str,
) -> dict | None:
    """Run Comprehend, Bedrock, and optional S3 save for one section and store in session state."""
    comp_result = run_comprehend_suite(extracted_text)
    if not comp_result:
        return None

    bedrock_result = run_bedrock_rubric_audit(provider, section_topic, extracted_text, model_id)
    if not bedrock_result:
        return None
    
    provider_slug = (
        "amazon"
        if provider == "Amazon (AWS)"
        else re.sub(r"[^a-z0-9]+", "_", provider.lower()).strip("_")
    )
    section_slug = re.sub(r"[^a-z0-9]+", "_", section_topic.lower()).strip("_")

    record = {
        "id": f"{provider_slug}_{section_slug}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "section": section_topic,
        "pages": pages_label,
        "char_count": len(extracted_text),
        "comprehend": comp_result,
        "bedrock": bedrock_result,
        "excerpt_preview": extracted_text[:600],
    }

    st.session_state["analysis_records"] = [
        r for r in st.session_state["analysis_records"] if r["id"] != record["id"]
    ] + [record]

    if save_to_s3 and s3_bucket:
        key = f"{s3_prefix.rstrip('/')}/{record['id']}.json"
        logged_aws_call(
            service="s3",
            operation="put_object",
            fn=clients["s3"].put_object,
            cost_fn=lambda _r, _kw: PRICE_TABLE["s3"]["put_or_list_per_1k"] / 1000.0,
            Bucket=s3_bucket,
            Key=key,
            Body=json.dumps(record, indent=2).encode("utf-8"),
            ContentType="application/json",
        )

    return record


# ---------------------------------------------------------------------------
# 5. SIDEBAR CONTROLS (S3 BUCKET, BEDROCK MODEL, LOGOUT)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    model_label = st.selectbox("Bedrock Model (`eu-west-1`)", list(ALLOWED_BEDROCK_MODELS.keys()))
    selected_model_id = ALLOWED_BEDROCK_MODELS[model_label]

    st.divider()
    st.subheader("Amazon S3 Storage")
    DEFAULT_BUCKET = "azhuzhan-research"  

    if st.button("List my S3 buckets"):
        b_resp = logged_aws_call(
            service="s3",
            operation="list_buckets",
            fn=clients["s3"].list_buckets,
            cost_fn=lambda _r, _kw: PRICE_TABLE["s3"]["put_or_list_per_1k"] / 1000.0,
        )
        if b_resp:
            st.session_state["buckets"] = [b["Name"] for b in b_resp.get("Buckets", [])]

    bucket_options = st.session_state.get("buckets", [])
    if bucket_options:
        default_idx = (
            bucket_options.index(DEFAULT_BUCKET)
            if DEFAULT_BUCKET in bucket_options
            else 0
        )
        s3_bucket = st.selectbox(
            f"Target S3 Bucket ({len(bucket_options)} in account)",
            options=bucket_options,
            index=default_idx,
        )
    else:
        s3_bucket = st.text_input(
            "Target S3 Bucket Name",
            value=DEFAULT_BUCKET,
            placeholder="e.g., azhuzhan-research",
        )

    s3_prefix = st.text_input("S3 Key Prefix", value="hw4-sustainability/")

    if s3_bucket and st.button("Load saved results from S3"):
        list_resp = logged_aws_call(
            service="s3",
            operation="list_objects_v2",
            fn=clients["s3"].list_objects_v2,
            cost_fn=lambda _r, _kw: PRICE_TABLE["s3"]["put_or_list_per_1k"] / 1000.0,
            Bucket=s3_bucket,
            Prefix=s3_prefix,
        )
        if list_resp:
            all_keys = [obj["Key"] for obj in list_resp.get("Contents", [])]
            json_keys = [k for k in all_keys if k.endswith(".json")]
            loaded = []
            for k in json_keys:
                obj_resp = logged_aws_call(
                    service="s3",
                    operation="get_object",
                    fn=clients["s3"].get_object,
                    cost_fn=lambda _r, _kw: PRICE_TABLE["s3"]["get_per_1k"] / 1000.0,
                    Bucket=s3_bucket,
                    Key=k,
                )
                if obj_resp:
                    loaded.append(json.loads(obj_resp["Body"].read().decode("utf-8")))

            # Also load the audit run's AWS call log (from S3 if present, else repo data/)
            log_csv_key = next((k for k in all_keys if k.endswith("aws_call_log.csv")), None)
            if log_csv_key:
                log_resp = logged_aws_call(
                    service="s3",
                    operation="get_object",
                    fn=clients["s3"].get_object,
                    cost_fn=lambda _r, _kw: PRICE_TABLE["s3"]["get_per_1k"] / 1000.0,
                    Bucket=s3_bucket,
                    Key=log_csv_key,
                )
                if log_resp:
                    saved_df = pd.read_csv(io.BytesIO(log_resp["Body"].read()))
                    st.session_state["saved_aws_logs"] = saved_df.to_dict(orient="records")
            elif os.path.exists("data/aws_call_log.csv"):
                saved_df = pd.read_csv("data/aws_call_log.csv")
                st.session_state["saved_aws_logs"] = saved_df.to_dict(orient="records")

            if loaded:
                st.session_state["analysis_records"] = loaded
                st.success(
                    f"Loaded {len(loaded)} analysis records from S3 "
                    f"(plus {len(st.session_state['saved_aws_logs'])} logged AWS calls from the saved run)."
                )
            else:
                st.info("No JSON analysis files found under that prefix.")

    st.divider()
    if st.button("Log out"):
        st.session_state["authenticated"] = False
        st.rerun()

# ---------------------------------------------------------------------------
# 6. MAIN INTERFACE
# ---------------------------------------------------------------------------
st.title("🌿 Comparing Cloud Providers' Environmental Reports")
st.markdown(
    "**Research Question:** *How consistently and comprehensively do major cloud providers "
    "disclose the environmental impacts of their infrastructure?*  \n"
    "**Supporting Question:** *How do they communicate their environmental sustainability "
    "commitments, how measurable are these commitments, and what evidence do they provide "
    "about their progress?*"
)

tab_analyze, tab_compare, tab_hood = st.tabs(
    ["📄 1. Extract & Analyze Report Pages", "📊 2. Cross-Provider Comparison", "🔧 3. Under the Hood "]
)

# ---- TAB 1: INGEST & ANALYZE ----
with tab_analyze:
    DEFAULT_PROVIDERS = [
        "Amazon (AWS)",
        "Google",
        "Microsoft",
        "Oracle Cloud",
        "IBM Cloud",
        "Alibaba Cloud",
        "DigitalOcean",
        "Cloudflare",
    ]
    provider = st.selectbox(
        "1. Select or Type a Cloud Provider",
        options=DEFAULT_PROVIDERS,
        accept_new_options=True,
        placeholder="Choose a provider or type a new one...",
    )
    provider = (provider or "").strip()

    uploaded_pdf = st.file_uploader(
        "2. Upload Provider Sustainability Report PDF",
        type=["pdf"],
    )

    save_to_s3 = st.checkbox(
        "Save extracted text & JSON audit results to S3",
        value=bool(s3_bucket),
        disabled=not bool(s3_bucket),
    )

    # --- FAST MODE BLOCK STARTS HERE ---
    st.markdown("### Two-Step Analysis: Bedrock Page Selection & Manual Review")
    st.caption(
        "Step A removes boilerplate headers and endnotes locally ($0) and asks Bedrock Nova Micro (~$0.0002) to recommend two pages per theme (narrative + metrics table). Step B lets you verify or edit those pages before sending them through Textract, Comprehend, and Bedrock."
    )

    if st.button(
        f"🧭 Step A: Auto-Detect Best 2 Pages/Theme for {provider}",
        disabled=(uploaded_pdf is None or not provider),
    ):
        with st.spinner("Stripping repeating headers & routing pages with Bedrock Nova Micro..."):
            routed = bedrock_route_pages_for_pdf(provider, uploaded_pdf.getvalue())
        if routed:
            st.session_state[f"routed_pages_{provider}"] = routed
            st.success("Proposed pages ready! Review or adjust below, then click Step B.")

    routed_plan = st.session_state.get(f"routed_pages_{provider}")
    if routed_plan:
        edited_plan: dict[str, list[int]] = {}
        for theme in SECTION_THEMES:
            info = routed_plan.get(theme, {"pages": [1], "reason": ""})
            default_str = ", ".join(str(p) for p in info["pages"])
            c_left, c_right = st.columns([1, 2])
            with c_left:
                p_str = st.text_input(
                    f"{theme}",
                    value=default_str,
                    key=f"edit_{provider}_{theme}",
                )
            with c_right:
                st.caption(f"Bedrock rationale: {info.get('reason', '—')}")
            try:
                edited_plan[theme] = [int(x.strip()) for x in p_str.split(",") if x.strip()]
            except ValueError:
                edited_plan[theme] = info["pages"]

        if st.button(
            f"🚀 Step B: Run Full 4-Section Audit for {provider}",
            type="primary",
            disabled=(uploaded_pdf is None or not provider),
        ):
            pdf_bytes = uploaded_pdf.getvalue()
            progress = st.progress(0, text="Starting 4-section AWS pipeline...")
            completed = []
            themes_list = list(edited_plan.items())

            for idx, (section_topic, page_nums) in enumerate(themes_list, start=1):
                progress.progress(
                    (idx - 1) / len(themes_list),
                    text=f"[{idx}/{len(themes_list)}] {provider} — {section_topic} (Pages {page_nums})...",
                )
                page_texts = []
                for p_num in page_nums:
                    try:
                        img_bytes = render_pdf_page_to_image_bytes(pdf_bytes, p_num)
                    except ValueError as ve:
                        st.error(str(ve))
                        continue
                    txt = run_textract_on_bytes(img_bytes)
                    if txt:
                        page_texts.append(f"--- Page {p_num} ---\n{txt}")

                extracted_text = "\n\n".join(page_texts)
                if not extracted_text:
                    st.warning(f"Textract returned no text for {section_topic} (pages {page_nums}).")
                    continue

                rec = process_single_section(
                    provider=provider,
                    section_topic=section_topic,
                    extracted_text=extracted_text,
                    pages_label=", ".join(str(p) for p in page_nums),
                    model_id=selected_model_id,
                    save_to_s3=save_to_s3,
                    s3_bucket=s3_bucket,
                    s3_prefix=s3_prefix,
                )
                if rec:
                    completed.append(rec)

            progress.progress(1.0, text="Batch complete!")
            if completed:
                st.success(
                    f"Finished **{len(completed)}/4** curated sections for **{provider}**! "
                    "Upload the next provider's PDF, or open **Tab 2** to compare."
                )
                summary_rows = [
                    {
                        "Section": r["section"],
                        "Pages": r["pages"],
                        "Sentiment": r["comprehend"]["sentiment"],
                        "Positive (%)": round(r["comprehend"]["sentiment_scores"]["Positive"] * 100, 1),
                        "Quant Density (/1K)": r["comprehend"]["quant_density_per_1k_words"],
                        "Avg Rubric (/3)": round(
                            sum(r["bedrock"].get("scores", {}).values())
                            / max(1, len(r["bedrock"].get("scores", {}))),
                            2,
                        ),
                    }
                    for r in completed
                ]
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
    # --- FAST MODE BLOCK ENDS HERE ---

    st.divider()
    with st.expander("🛠️ Manual Mode: Run a Single Specific Page or Pasted Text"):
        col1, col2 = st.columns(2)
        with col1:
            section_topic = st.selectbox("Report Section / Theme", SECTION_THEMES)
        with col2:
            page_numbers_str = st.text_input(
                "PDF Page(s) to Extract (1-indexed, comma-separated)",
                value="1",
            )

        manual_text = st.text_area(
            "Optional: Paste excerpt text directly (skips Textract if no PDF uploaded)",
            height=110,
        )

        if st.button("🚀 Run Single Section Pipeline"):
            extracted_text = ""
            if uploaded_pdf is not None:
                pdf_bytes = uploaded_pdf.getvalue()
                try:
                    pages = [int(p.strip()) for p in page_numbers_str.split(",") if p.strip()]
                except ValueError:
                    st.error("Please enter valid comma-separated page numbers (e.g. `4, 5`).")
                    st.stop()

                page_texts = []
                for p_num in pages:
                    with st.spinner(f"Rendering page {p_num} and running Amazon Textract..."):
                        try:
                            img_bytes = render_pdf_page_to_image_bytes(pdf_bytes, p_num)
                        except ValueError as ve:
                            st.error(str(ve))
                            continue
                        txt = run_textract_on_bytes(img_bytes)
                        if txt:
                            page_texts.append(f"--- Page {p_num} ---\n{txt}")
                extracted_text = "\n\n".join(page_texts)
            else:
                extracted_text = manual_text.strip()

            if not extracted_text:
                st.warning("No text extracted. Upload a PDF or paste text.")
            else:
                with st.spinner("Running Comprehend & Bedrock..."):
                    rec = process_single_section(
                        provider=provider,
                        section_topic=section_topic,
                        extracted_text=extracted_text,
                        pages_label=page_numbers_str if uploaded_pdf else "manual",
                        model_id=selected_model_id,
                        save_to_s3=save_to_s3,
                        s3_bucket=s3_bucket,
                        s3_prefix=s3_prefix,
                    )
                if rec:
                    st.success(f"Completed analysis for **{provider} — {section_topic}**!")
                    st.json(rec["bedrock"])

# ---- TAB 2: CROSS-PROVIDER COMPARISON ----
KNOWN_PROVIDER_COLORS = {
    "Amazon (AWS)": "#FF9900",
    "Google": "#4285F4",
    "Microsoft": "#107C10",
    "Oracle Cloud": "#C74634",
    "IBM Cloud": "#0F62FE",
    "Alibaba Cloud": "#FF6A00",
    "DigitalOcean": "#0080FF",
    "Cloudflare": "#F38020",
}
EXTRA_PALETTE = ["#7B2CBF", "#0096C7", "#2A9D8F", "#E63946", "#8D99AE", "#F4A261"]

with tab_compare:
    with st.expander("How to read the scores, metrics, and terms", expanded=False):
        st.markdown(
"""
**What the 0–3 Disclosure Scores Mean**

Each report section is graded by Amazon Bedrock on a **0–3 ordinal scale**. I use 0–3 instead of a 1–100 scale because sustainability disclosures are easiest to compare reliably across clear evidence tiers rather than arbitrary point differences:

| Score | Level | What it means in plain English |
| :---: | :--- | :--- |
| **0** | **Absent** | The topic is not mentioned in the section. |
| **1** | **Aspirational** | Broad goals or promises only, with no concrete numbers or baselines. |
| **2** | **Partial** | Includes specific metrics or targets, but misses a baseline year, full scope, or verification context. |
| **3** | **Comprehensive** | Gives concrete numbers, baselines or target years, and clear evidence of progress (including challenges or increases). |

---

**Why Some Scores Use Max and Others Use Mean**
- **Topic scores (Scope 1/2/3, Energy/PUE, Water, Circularity) use the Maximum:** A carbon chapter should not lose points just because it does not talk about water. Taking the highest score achieved across the report measures each provider's best actual disclosure on that topic.
- **Accountability scores (Commitment Measurability, Progress Evidence & Candor) use the Mean:** Every section reveals how clearly a company states targets and backs them with evidence, so averaging across all four sections reflects overall consistency.

---

**App Metrics & Sustainability Terms**
- **Positive Tone (%) — Amazon Comprehend:** Estimates how upbeat or promotional the wording is (not whether environmental performance is good or bad). Lower values mean more neutral, matter-of-fact reporting.
- **Quant Density (per 1,000 words) — Amazon Comprehend:** Counts how many numbers, percentages, units (`QUANTITY`), and years/deadlines (`DATE`) appear per 1,000 words. Higher density indicates more specific, measurable reporting.
- **Scope 1 / 2 / 3 Emissions:** **Scope 1** = direct emissions (e.g., backup generators, delivery fleets); **Scope 2** = indirect emissions from purchased electricity; **Scope 3** = value-chain emissions (e.g., manufacturing servers, building data centers, shipping).
- **PUE (Power Usage Effectiveness):** Total data-center energy divided by IT computing energy. `1.0` is the theoretical ideal (zero cooling/overhead waste); **lower is better**.
- **WUE (Water Usage Effectiveness):** Liters of cooling water used per kilowatt-hour (kWh) of IT power; **lower is better**.
- **CFE (Carbon-Free Energy):** Clean electricity matched on the local grid. *100% annual renewable match* balances totals over a full year, while *24/7 CFE* aims to match clean power every hour on the same local grid.
- **Hardware Circularity:** Reusing, refurbishing, and recycling decommissioned servers, batteries, and data-center components instead of sending them to landfill.
"""
        )
    records = st.session_state["analysis_records"]
    if not records:
        st.info("Analyze at least one report (or load saved results from S3) to view comparisons.")
    else:
        rows = []
        for r in records:
            sc = r["bedrock"].get("scores", {})
            row = {
                "Provider": r["provider"],
                "Section": r["section"],
                "Page": r.get("pages", ""),
                "Sentiment": r["comprehend"]["sentiment"],
                "Positive (%)": round(r["comprehend"]["sentiment_scores"]["Positive"] * 100, 1),
                "Neutral (%)": round(r["comprehend"]["sentiment_scores"]["Neutral"] * 100, 1),
                "Quant Density (/1K words)": r["comprehend"]["quant_density_per_1k_words"],
                "Quantity Entities": r["comprehend"]["quantity_entities"],
                "Date Entities": r["comprehend"]["date_entities"],
            }
            for key, label in RUBRIC_DIMENSIONS:
                row[label] = sc.get(key, 0)
            rows.append(row)

        df = pd.DataFrame(rows)
        providers_present = sorted(df["Provider"].unique().tolist())
        extra_iter = iter(EXTRA_PALETTE)
        color_range = [
            KNOWN_PROVIDER_COLORS.get(p) or next(extra_iter, "#6C757D")
            for p in providers_present
        ]
        PROVIDER_COLORS = alt.Scale(domain=providers_present, range=color_range)

        # --- 1. MAIN CHART: UN-CROWDED 2-LINE LABELS + HONEST MAX/MEAN AGGREGATION ---
        st.subheader("Environmental Disclosure Scores by Provider (0–3 Rubric)")
        st.caption(
            "Topic scores show the highest rating each provider reaches in its report so unrelated chapters don't pull the score down; measurability and evidence scores are averaged across analyzed sections."
        )

        topic_labels = [label for _, label in RUBRIC_DIMENSIONS[:4]]
        cross_labels = [label for _, label in RUBRIC_DIMENSIONS[4:]]
        agg_df = pd.concat(
            [df.groupby("Provider")[topic_labels].max(), df.groupby("Provider")[cross_labels].mean()],
            axis=1,
        ).reset_index()

        short_wrapped = {
            "Scope 1/2/3 Emissions Transparency": "Scope 1/2/3|Emissions (Max)",
            "AI & Data Center Energy / PUE Disclosure": "AI & Data Center|Energy/PUE (Max)",
            "Water Usage & Water-Stress Disclosure": "Water & Stress|Disclosure (Max)",
            "Hardware Circularity & E-Waste Disclosure": "Hardware|Circularity (Max)",
            "Commitment Measurability (Baselines & Targets)": "Commitment|Measurability (Mean)",
            "Evidence of Progress & Candor on Setbacks": "Progress Evidence|& Candor (Mean)",
        }
        wrapped_order = [short_wrapped[label] for _, label in RUBRIC_DIMENSIONS]

        melted = agg_df.melt(
            id_vars="Provider", var_name="Dimension", value_name="Score (0-3)"
        )
        melted["WrappedLabel"] = melted["Dimension"].map(short_wrapped)

        main_chart = (
            alt.Chart(melted)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "WrappedLabel:N",
                    sort=wrapped_order,
                    title=None,
                    axis=alt.Axis(
                        labelAngle=0,
                        labelLimit=240,
                        labelPadding=10,
                        labelExpr="split(datum.label, '|')",
                    ),
                ),
                y=alt.Y("Score (0-3):Q", scale=alt.Scale(domain=[0, 3.1]), title="Rubric Score (0–3)"),
                color=alt.Color(
                    "Provider:N",
                    scale=PROVIDER_COLORS,
                    legend=alt.Legend(orient="top", title=None),
                ),
                xOffset=alt.XOffset("Provider:N"),
                tooltip=[
                    "Provider",
                    "Dimension",
                    alt.Tooltip("Score (0-3):Q", format=".2f"),
                ],
            )
            .properties(height=390)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(main_chart, use_container_width=True)

        # --- 2. SECTION DROPDOWN: 100% LIVE AWS DRILLDOWN ---
        st.divider()
        st.subheader("🔎 Explore by Report Section (Live AWS Outputs)")

        available_sections = [s for s in SECTION_THEMES if s in df["Section"].values]
        selected_section = st.selectbox(
            "Select a Report Section to Compare Across Providers",
            available_sections or SECTION_THEMES,
            key="compare_section_dropdown",
        )

        sec_df = df[df["Section"] == selected_section]
        if not sec_df.empty:
            c_left, c_right = st.columns(2)

            with c_left:
                tone_chart = (
                    alt.Chart(sec_df)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("Provider:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Positive (%):Q", scale=alt.Scale(domain=[0, 100]), title="Positive Sentiment (%)"),
                        color=alt.Color("Provider:N", scale=PROVIDER_COLORS, legend=None),
                        tooltip=["Provider", "Sentiment", "Positive (%)", "Neutral (%)"],
                    )
                    .properties(height=280, title="Communication Tone (Amazon Comprehend)")
                )
                st.altair_chart(tone_chart, use_container_width=True)

            with c_right:
                quant_chart = (
                    alt.Chart(sec_df)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("Provider:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Quant Density (/1K words):Q", title="QUANTITY + DATE Entities / 1K Words"),
                        color=alt.Color("Provider:N", scale=PROVIDER_COLORS, legend=None),
                        tooltip=[
                            "Provider",
                            "Quant Density (/1K words)",
                            "Quantity Entities",
                            "Date Entities",
                        ],
                    )
                    .properties(height=280, title="Quantitative Specificity (Amazon Comprehend)")
                )
                st.altair_chart(quant_chart, use_container_width=True)

            # Section-specific Bedrock Rubric Profile (line chart across the 6 rubric dimensions)
            sec_dim_labels = [label for _, label in RUBRIC_DIMENSIONS]
            sec_melted = sec_df.melt(
                id_vars="Provider",
                value_vars=sec_dim_labels,
                var_name="Dimension",
                value_name="Score (0-3)",
            )
            sec_melted["WrappedLabel"] = (sec_melted["Dimension"].map(short_wrapped).str.replace(" (Max)", "", regex=False).str.replace(" (Mean)", "", regex=False))
            sec_order = [lbl.replace(" (Max)", "").replace(" (Mean)", "") for lbl in wrapped_order]
            sec_profile = (
                alt.Chart(sec_melted)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X(
                        "WrappedLabel:N",
                        sort=sec_order,
                        title=None,
                        axis=alt.Axis(
                            labelAngle=0,
                            labelLimit=240,
                            labelPadding=10,
                            labelExpr="split(datum.label, '|')",
                        ),
                    ),
                    y=alt.Y("Score (0-3):Q", scale=alt.Scale(domain=[0, 3.1]), title="Section Rubric Score (0–3)"),
                    color=alt.Color(
                        "Provider:N",
                        scale=PROVIDER_COLORS,
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    xOffset=alt.XOffset("Provider:N"),
                    tooltip=["Provider", "Dimension", "Score (0-3)"],
                )
                .properties(height=310, title=f"Bedrock Rubric Scores — {selected_section}")
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(sec_profile, use_container_width=True)

            # Side-by-side audited evidence & gaps cards (max 3 cards per row)
            sec_records = [r for r in records if r["section"] == selected_section]
            cols_per_row = min(3, len(sec_records))

            for i in range(0, len(sec_records), 3):
                row_records = sec_records[i : i + 3]
                cols = st.columns(cols_per_row)
                for col, rec in zip(cols, row_records):
                    with col:
                        with st.container(border=True):
                            st.markdown(f"**{rec['provider']}** *(pp. {rec.get('pages', '—')})*")
                            style = rec["bedrock"].get("communication_style", "")
                            if style:
                                st.caption(style)
                            ev = rec["bedrock"].get("evidence_cited", [])
                            gaps = rec["bedrock"].get("gaps_or_limitations", [])
                            if ev:
                                st.markdown("**Evidence cited (Bedrock):**")
                                for item in ev[:3]:
                                    st.markdown(f"- {item}")
                            if gaps:
                                st.markdown("**Gaps flagged (Bedrock):**")
                                for g in gaps[:2]:
                                    st.markdown(f"- {g}")

        # --- 3. FULL AUDIT TABLE, SYNTHESIS & EXPORT ---
        st.divider()
        with st.expander("📋 View Full Structured Audit Table (All Sections)", expanded=False):
            st.dataframe(df, use_container_width=True)

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🧠 Generate Cross-Provider Synthesis (Bedrock)"):
                with st.spinner("Synthesizing cross-provider findings..."):
                    syn = run_bedrock_synthesis(records, selected_model_id)
                    if syn:
                        st.session_state["synthesis_text"] = syn
        with col_btn2:
            st.download_button(
                label="⬇️ Download analysis_results.json (for generate_charts.py)",
                data=json.dumps(records, indent=2),
                file_name="analysis_results.json",
                mime="application/json",
            )

        if st.session_state["synthesis_text"]:
            st.subheader("Bedrock Comparative Synthesis")
            st.markdown(st.session_state["synthesis_text"])

# ---- TAB 3: UNDER THE HOOD PANEL ----
with tab_hood:
    st.subheader("Under the Hood — AWS API Call Log")
    live_logs = [{**row, "Source": "Live session"} for row in st.session_state["aws_logs"]]
    saved_logs = [{**row, "Source": "Saved run"} for row in st.session_state["saved_aws_logs"]]

    if not live_logs and not saved_logs:
        st.info("No AWS calls logged yet. Run an analysis or load saved results from S3.")
    else:
        if saved_logs and live_logs:
            view_mode = st.radio(
                "Call log view",
                ["All (Saved Run + Live Session)", "Live Session Only", "Saved Run Only"],
                horizontal=True,
            )
            if view_mode == "Live Session Only":
                logs_to_show = live_logs
            elif view_mode == "Saved Run Only":
                logs_to_show = saved_logs
            else:
                logs_to_show = saved_logs + live_logs
        elif saved_logs:
            logs_to_show = saved_logs
        else:
            logs_to_show = live_logs

        log_df = pd.DataFrame(logs_to_show)
        ok_df = log_df[log_df["Status"] == "OK"]
        total_cost = ok_df["Est. Cost ($)"].sum()
        svc_ok_counts = ok_df.groupby("Service")["Operation"].count()
        services_meeting_min = int((svc_ok_counts >= 5).sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Successful Calls (target ≥ 30)", len(ok_df))
        m2.metric("Services Meeting ≥ 5 Calls", f"{services_meeting_min} / {ok_df['Service'].nunique()}")
        m3.metric("Avg Latency", f"{ok_df['Latency (ms)'].mean():.0f} ms" if len(ok_df) else "—")
        m4.metric("Est. Cost", f"${total_cost:.5f}")

        if saved_logs and live_logs:
            st.caption(
                f"Includes {len(saved_logs)} calls from the saved audit run and "
                f"{len(live_logs)} live AWS calls made in this session."
            )

        st.markdown("**Successful Calls per Service** (target: ≥ 5 calls per service)")
        svc_counts = (
            ok_df.groupby("Service")
            .agg(Calls=("Operation", "count"), Est_Cost_USD=("Est. Cost ($)", "sum"))
            .reset_index()
        )
        svc_counts["Meets ≥ 5 Target"] = svc_counts["Calls"].apply(lambda c: "Yes" if c >= 5 else "No")
        st.dataframe(
            svc_counts.style.format({"Est_Cost_USD": "${:.6f}"}),
            use_container_width=True,
        )

        st.markdown("**Call-Level Log (Source, Service, Operation, Request ID, Latency, Estimated Cost)**")
        ordered_cols = [
            c
            for c in ["Source", "Time", "Service", "Operation", "Request ID", "Latency (ms)", "Est. Cost ($)", "Status"]
            if c in log_df.columns
        ]
        st.dataframe(
            log_df[ordered_cols].style.format({"Est. Cost ($)": "${:.6f}", "Latency (ms)": "{:.1f}"}),
            use_container_width=True,
        )

        c_dl, c_s3 = st.columns(2)
        with c_dl:
            st.download_button(
                "Download AWS Call Log (CSV)",
                data=log_df[ordered_cols].to_csv(index=False),
                file_name="aws_call_log.csv",
                mime="text/csv",
            )
        with c_s3:
            if s3_bucket and st.button("Save Call Log to S3"):
                logged_aws_call(
                    service="s3",
                    operation="put_object",
                    fn=clients["s3"].put_object,
                    cost_fn=lambda _r, _kw: PRICE_TABLE["s3"]["put_or_list_per_1k"] / 1000.0,
                    Bucket=s3_bucket,
                    Key=f"{s3_prefix.rstrip('/')}/aws_call_log.csv",
                    Body=log_df.drop(columns=["Source"], errors="ignore").to_csv(index=False).encode("utf-8"),
                    ContentType="text/csv",
                )
                st.success(f"Saved call log to `s3://{s3_bucket}/{s3_prefix.rstrip('/')}/aws_call_log.csv`.")