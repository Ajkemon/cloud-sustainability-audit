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

# ---------------------------------------------------------------------------
# 1. PAGE CONFIG & MANDATORY LOGIN GATE (B1: st.stop() before anything else)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Cloud Sustainability Disclosure Auditor",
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

    st.title("🔐 Cloud Sustainability Disclosure Auditor")
    st.caption("Sign in to access the AWS-powered environmental report analysis tool.")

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
# 2. CONSTANTS, THEME KEYWORDS & AWS PRICING TABLE (C2, C5)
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

SECTION_THEMES = {
    "Executive Summary & Goals": [
        "executive summary", "at a glance", "highlights", "net-zero", "net zero",
        "carbon negative", "water positive", "zero waste", "our goals", "targets",
        "2030", "2040", "progress", "commitment", "climate pledge",
    ],
    "Carbon Footprint (Scope 1/2/3)": [
        "scope 1", "scope 2", "scope 3", "market-based", "location-based",
        "co2e", "mtco2", "tco2", "greenhouse gas", "ghg", "carbon footprint",
        "total emissions", "value chain", "emissions",
    ],
    "Data Center Energy, PUE & AI": [
        "pue", "power usage effectiveness", "data center", "data centers",
        "carbon-free energy", "renewable energy", "clean energy", "electricity",
        "artificial intelligence", "ai workload", "ai infrastructure", "grid",
        "mwh", "gwh", "twh", "megawatt", "gigawatt",
    ],
    "Water Stewardship & Circularity": [
        "water", "wue", "water usage effectiveness", "water positive",
        "replenish", "watershed", "water-stressed", "circular", "circularity",
        "e-waste", "zero waste", "hardware", "reuse", "recycl",
    ],
}

METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?%|\b20[2-5]\d\b|\b(?:mtco2e?|tco2e?|co2e|mwh|gwh|twh|pue|wue|gallons?|liters?|metric tons?)\b",
    re.IGNORECASE,
)
SKIP_HEADER_RE = re.compile(
    r"table of contents|glossary|forward-looking statements|independent assurance|appendix",
    re.IGNORECASE,
)

RUBRIC_DIMENSIONS = [
    ("emissions_transparency", "Scope 1/2/3 Emissions Transparency"),
    ("ai_energy_pue", "AI & Data Center Energy / PUE Disclosure"),
    ("water_disclosure", "Water Usage & Water-Stress Disclosure"),
    ("circularity_waste", "Hardware Circularity & E-Waste Disclosure"),
    ("commitment_measurability", "Commitment Measurability (Baselines & Targets)"),
    ("evidence_and_candor", "Evidence of Progress & Candor on Setbacks"),
]

# ---------------------------------------------------------------------------
# 3. SESSION STATE & AWS CLIENTS (B2: no keys in code)
# ---------------------------------------------------------------------------
if "aws_logs" not in st.session_state:
    st.session_state["aws_logs"] = []
if "analysis_records" not in st.session_state:
    st.session_state["analysis_records"] = []
if "synthesis_text" not in st.session_state:
    st.session_state["synthesis_text"] = ""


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


from collections import Counter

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
        if pnum in (2, 3):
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
    prompt = f"""You are writing the analytical findings for a research study on:
Main Question: How consistently and comprehensively do major cloud providers disclose the environmental impacts of their infrastructure?
Supporting Question: How do they communicate their environmental sustainability commitments, how measurable are these commitments, and what evidence do they provide about their progress?

Based strictly on the structured AWS Comprehend and Bedrock audit data below, write a crisp 3-paragraph comparative synthesis contrasting Amazon, Google, and Microsoft on:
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

    record = {
        "id": f"{provider.split()[0].lower()}_{re.sub(r'[^a-z0-9]+', '_', section_topic.lower()).strip('_')}",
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
    s3_bucket = st.text_input(
        "Target S3 Bucket Name",
        value=bucket_options[0] if bucket_options else "",
        placeholder="e.g., ceu-hw4-sustainability-yourname",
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
            keys = [
                obj["Key"]
                for obj in list_resp.get("Contents", [])
                if obj["Key"].endswith(".json")
            ]
            loaded = []
            for k in keys:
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
            if loaded:
                st.session_state["analysis_records"] = loaded
                st.success(f"Loaded {len(loaded)} analysis records from S3.")
            else:
                st.info("No JSON analysis files found under that prefix.")

    st.divider()
    if st.button("Log out"):
        st.session_state["authenticated"] = False
        st.rerun()

# ---------------------------------------------------------------------------
# 6. MAIN INTERFACE
# ---------------------------------------------------------------------------
st.title("🌿 Cloud Provider Environmental Disclosure Auditor")
st.markdown(
    "**Research Question:** *How consistently and comprehensively do major cloud providers "
    "disclose the environmental impacts of their infrastructure?*  \n"
    "**Supporting Question:** *How do they communicate their environmental sustainability "
    "commitments, how measurable are these commitments, and what evidence do they provide "
    "about their progress?*"
)

tab_analyze, tab_compare, tab_hood = st.tabs(
    ["📄 1. Extract & Analyze Report Pages", "📊 2. Cross-Provider Comparison", "🔧 3. Under the Hood (AWS Logs)"]
)

# ---- TAB 1: INGEST & ANALYZE ----
with tab_analyze:
    provider = st.selectbox("1. Select Cloud Provider", ["Amazon (AWS)", "Google", "Microsoft"])

    uploaded_pdf = st.file_uploader(
        "2. Upload Provider Sustainability Report PDF",
        type=["pdf"],
    )

    save_to_s3 = st.checkbox(
        "Save extracted text & JSON audit results to S3",
        value=bool(s3_bucket),
        disabled=not bool(s3_bucket),
    )

    # --- REPLACED FAST MODE BLOCK STARTS HERE ---
    st.markdown("### 🧭 Automated 2-Stage Pipeline: TOC-Guided Bedrock Router + Human Review")
    st.caption(
        "Stage 1 strips repeating navigation headers and endnotes locally ($0), then uses Bedrock Nova Micro (~$0.0002) "
        "to propose the 2 best pages (narrative + data table) per theme. Review or edit below before running Textract/Comprehend/Bedrock."
    )

    if st.button(
        f"🧭 Step A: Auto-Detect Best 2 Pages/Theme for {provider}",
        disabled=uploaded_pdf is None,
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
            disabled=uploaded_pdf is None,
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
    # --- REPLACED FAST MODE BLOCK ENDS HERE ---

    st.divider()
    with st.expander("🛠️ Manual Mode: Run a Single Specific Page or Pasted Text"):
        col1, col2 = st.columns(2)
        with col1:
            section_topic = st.selectbox("Report Section / Theme", list(SECTION_THEMES.keys()))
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
with tab_compare:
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
        st.subheader("Structured Audit Results Table")
        st.dataframe(df, use_container_width=True)

        dim_labels = [label for _, label in RUBRIC_DIMENSIONS]
        melted = (
            df.groupby("Provider")[dim_labels]
            .mean()
            .reset_index()
            .melt(id_vars="Provider", var_name="Dimension", value_name="Avg Score (0-3)")
        )
        chart = (
            alt.Chart(melted)
            .mark_bar()
            .encode(
                x=alt.X("Dimension:N", sort=dim_labels, axis=alt.Axis(labelAngle=-25)),
                y=alt.Y("Avg Score (0-3):Q", scale=alt.Scale(domain=[0, 3])),
                color="Provider:N",
                xOffset="Provider:N",
                tooltip=["Provider", "Dimension", alt.Tooltip("Avg Score (0-3):Q", format=".2f")],
            )
            .properties(height=360, title="Average Disclosure Rubric Score by Provider")
        )
        st.altair_chart(chart, use_container_width=True)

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

# ---- TAB 3: UNDER THE HOOD PANEL (C4, C5) ----
with tab_hood:
    st.subheader("🔧 Under the Hood — Live AWS API Call Log")
    logs = st.session_state["aws_logs"]
    if not logs:
        st.info("No AWS calls made in this session yet.")
    else:
        log_df = pd.DataFrame(logs)
        ok_df = log_df[log_df["Status"] == "OK"]
        total_cost = log_df["Est. Cost ($)"].sum()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Successful Calls", f"{len(ok_df)} / 30 target")
        m2.metric("Services Used", ok_df["Service"].nunique())
        m3.metric("Avg Latency", f"{ok_df['Latency (ms)'].mean():.0f} ms" if len(ok_df) else "—")
        m4.metric("Est. Session Cost", f"${total_cost:.5f}")

        st.markdown("**Successful Calls per Service** (assignment target: ≥ 5 per service):")
        svc_counts = (
            ok_df.groupby("Service")
            .agg(Calls=("Operation", "count"), Est_Cost_USD=("Est. Cost ($)", "sum"))
            .reset_index()
        )
        st.dataframe(svc_counts, use_container_width=True)

        st.markdown("**Every AWS Call (Service, Operation, Request ID, Latency, Estimated Cost):**")
        st.dataframe(
            log_df.style.format({"Est. Cost ($)": "${:.6f}", "Latency (ms)": "{:.1f}"}),
            use_container_width=True,
        )

        st.download_button(
            "⬇️ Download AWS Call Log CSV (for README ## Costs)",
            data=log_df.to_csv(index=False),
            file_name="aws_call_log.csv",
            mime="text/csv",
        )