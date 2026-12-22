# Cloud Provider Environmental Disclosure Audit (AWS-Powered Streamlit App)

## Team
- **Azhar Serik** — Amazon Textract (PDF page OCR extraction), Amazon S3 (artifact storage and retrieval), Amazon Comprehend (sentiment, entity density, key phrases) & Amazon Bedrock (TOC-guided page routing, structured rubric audit & comparative synthesis)

## App
Live Streamlit Community Cloud app: [https://cloud-sustainability-audit.streamlit.app/](https://cloud-sustainability-audit.streamlit.app/)

*(Login credentials are submitted separately via Moodle and are never stored in this repository.)*

**Quick start (no PDF upload needed):** After logging in, click **Load saved results from S3** in the left sidebar (pre-filled with bucket `azhuzhan-research` and prefix `hw4-sustainability/`) to load all 12 audited sections into **Tab 2** and the full AWS call log into **Tab 3**. From there, you can also run a live **Bedrock** synthesis in Tab 2, or test **Tab 1** with any sustainability PDF or pasted text.

## Problem
Amazon, Google, and Microsoft are building out data centers for AI and cloud computing at the same time they have committed to net-zero, carbon-negative, and water-positive targets. Because their reports vary widely in scope and format, it is hard to tell how transparently they report that footprint or how much real progress backs up their claims.

- **Primary Research Question:** How consistently and comprehensively do major cloud providers disclose the environmental impacts of their infrastructure?
- **Supporting Question:** How do they communicate their environmental sustainability commitments, how measurable are these commitments, and what evidence do they provide about their progress?

## Data
I analyzed the flagship official environmental sustainability reports covering FY2025 performance across all three hyperscalers:
- **Amazon**: [2025 Amazon Sustainability Report (PDF)](https://sustainability.aboutamazon.com/2025-amazon-sustainability-report.pdf) *(supplementary context: [2025 Sustainability Report: AWS Summary](https://sustainability.aboutamazon.com/reports))*
- **Google**: [Google 2026 Environmental Report (PDF)](https://sustainability.google/files/google-2026-environmental-report.pdf)
- **Microsoft**: [Microsoft 2026 Environmental Sustainability Report (PDF)](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/msc/documents/presentations/CSR/2026-Microsoft-Environmental-Sustainability-Report-PDF.pdf) *(supplementary context: [2026 Environmental Data Fact Sheet (PDF)](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/msc/documents/presentations/CSR/2026-Microsoft-Environmental-Data-Fact-Sheet-PDF.pdf))*

To ensure balanced cross-provider comparability while controlling OCR and LLM costs, I audited **29 curated pages** across 4 comparable core themes (combining narrative strategy pages with quantitative data tables):

| Section / Theme | Amazon (AWS) — 9 pages | Google — 11 pages | Microsoft — 9 pages |
|:---|:---|:---|:---|
| **Executive Summary & Goals** | pp. 3, 5, 6 | pp. 4, 5, 8 | pp. 6, 8, 62 |
| **Carbon Footprint (Scope 1/2/3)** | pp. 7, 46 | pp. 70, 90 | pp. 30, 54 |
| **Data Center Energy, PUE & AI** | pp. 10, 11 | pp. 15, 19, 72 | pp. 22, 23 |
| **Water Stewardship & Circularity** | pp. 15, 19 | pp. 35, 40, 96 | pp. 24, 26 |

## Method
The Streamlit app (`streamlit_app.py`) runs a four-service AWS pipeline in `eu-west-1` with live call-level observability (service, operation, Request ID, latency, and estimated cost) in the **Under the Hood** panel. While this study evaluates Amazon, Google, and Microsoft, the app also accepts any preset or custom cloud provider (with dynamic chart color mapping and provider-agnostic Bedrock synthesis) so additional sustainability reports can be audited directly alongside the saved results:

1. **Two-Stage Page Selection (`eu.amazon.nova-micro-v1:0` + Human-in-the-Loop Verification):** An initial keyword-only prototype was misled by recurring navigation bars and dense endnotes. I upgraded the app to strip repeating headers/footers and endnotes locally ($0), send a clean Table of Contents + page digest to **Amazon Bedrock (`eu.amazon.nova-micro-v1:0`)** to propose candidate pages, and verify/adjust those pages in the UI before OCR. This human-in-the-loop check caught small-model routing errors (e.g., substituting Google's EY-assured tables on pp. 90 & 96 and Microsoft's datacenter PUE/WUE pages on pp. 22–26).
2. **Amazon Textract (`detect_document_text`):** Renders each verified PDF page to PNG/JPEG bytes and extracts machine-readable text (29 pages total).
3. **Amazon Comprehend (`detect_sentiment`, `detect_entities`, `detect_key_phrases`):** Samples balanced text evenly across all pages in each section (within Comprehend's 5,000-byte synchronous limit) to measure **communication framing** (% positive vs. neutral tone) and **Quantitative Entity Density** (`QUANTITY` + `DATE` entities per 1,000 words) as an objective proxy for measurability.
4. **Amazon Bedrock (`converse` with `eu.amazon.nova-lite-v1:0`):** Evaluates each section against a standardized 6-dimension Environmental Disclosure Rubric (0–3 scale) in strict JSON, extracting commitments, cited evidence, and disclosure gaps, followed by a cross-provider comparative synthesis.
5. **Amazon S3 (`put_object`, `list_buckets`, `list_objects_v2`, `get_object`):** Persists the 12 structured JSON audit outputs in `s3://azhuzhan-research/hw4-sustainability/` so saved analyses—along with the saved run's call log (`aws_call_log.csv`)—can be reloaded live on Streamlit Community Cloud and inspected next to live session calls.

**Rubric Scale (0–3) & Key Metrics:** Each section is scored on a 4-point ordinal scale rather than a 0–100 score to keep LLM grading consistent across clear evidence tiers: **0** = not mentioned; **1** = high-level ambition without numbers; **2** = quantitative metric or target with partial scope or missing baseline; **3** = specific metrics, baseline/target years, and concrete progress evidence. Key terms used below include **Scope 1/2/3** (direct, purchased-electricity, and value-chain emissions), **PUE** (Power Usage Effectiveness — total facility energy divided by IT energy; closer to `1.0` is better), **WUE** (Water Usage Effectiveness — liters of cooling water per kWh of IT power; lower is better), **CFE** (Carbon-Free Energy), **Positive Tone (%)** (Comprehend's estimate of promotional vs. neutral wording), and **Quant. Entities / 1K Words** (`QUANTITY` + `DATE` mentions per 1,000 words).

**Aggregation Design:** In [`generate_charts.py`](generate_charts.py) (reading [`data/analysis_results.json`](data/analysis_results.json)), rubric aggregation is split into two measures so unrelated chapters do not pull topic scores down with zeros:
- **Topic-Specific Disclosure Completeness** (*Scope 1/2/3 Emissions*, *AI & Data Center Energy/PUE*, *Water & Stress*, *Hardware Circularity*): **Maximum score** achieved across the provider's report.
- **Cross-Cutting Accountability** (*Commitment Measurability*, *Progress Evidence & Candor*): **Mean score** across all 4 sections.

## Results

### Summary Table

| Provider     | Sections | Avg. Positive Tone (%) | Quant. Entities / 1K Words | Topic Disclosure Avg (/3) | Accountability Avg (/3) | Composite Score (/3) |
|:-------------|---------:|-----------------------:|---------------------------:|--------------------------:|------------------------:|---------------------:|
| Amazon (AWS) |        4 |                   9.08 |                      76.55 |                      3.00 |                    2.38 |                 2.79 |
| Google       |        4 |                  26.84 |                      95.88 |                      3.00 |                    2.25 |                 2.75 |
| Microsoft    |        4 |                  12.70 |                      34.25 |                      2.75 |                    2.38 |                 2.62 |

### Chart 1: Disclosure Completeness Across Infrastructure Impact Dimensions
![Disclosure Heatmap](charts/chart1_disclosure_heatmap.png)

### Chart 2: Communication Tone vs. Quantitative Measurability
![Tone vs Measurability](charts/chart2_tone_vs_measurability.png)

### Chart 3: Commitment Measurability vs. Verified Progress Evidence
![Commitment vs Evidence](charts/chart3_commitment_vs_evidence.png)

### Provider-by-Provider Commitments, Evidence & Gaps (Bedrock Audit)

| Provider | Key Commitments Audited | Concrete FY25 Infrastructure Evidence Cited | Key Disclosure Gaps Flagged |
|:---|:---|:---|:---|
| **Amazon (AWS)** | Net-zero across global operations by 2040; 100% renewable electricity match by 2025; water-positive data centers by 2030 | Global PUE **1.14**; global data-center WUE **0.12 L/kWh** (−938M L cooling water); **131,000 GWh** annual CFE; **75%** toward water-positive goal; 2025 footprint **80.85 MMT CO₂e** (+16% YoY, carbon intensity −38% since 2019); >1M hard drives avoided via RRL | Consolidated corporate reporting blends retail, logistics, and AWS without an AWS-only Scope 1/2/3 breakdown; limited discussion of operational setbacks on energy pages |
| **Google** | Net-zero across operations & value chain by 2030; 24/7 CFE on every grid by 2030; replenish 120% of freshwater consumed | Fleet-wide PUE **1.09**; **65%** hourly global CFE; 100% annual renewable match (9th straight year); Scope 1 **86,100 tCO₂e**, Scope 2 **2.8M tCO₂e**, Scope 3 **11.6M tCO₂e**; **10.9B gal** water consumed (**78%** replenished); **88%** data-center waste diversion & **7.5M** components harvested | Scope 3 relies on "ambition-based" boundary exclusions and market instruments beyond standard GHGP; narrative water/circularity pages omit explicit baseline years alongside headline metrics |
| **Microsoft** | Carbon negative, water positive, and zero waste by 2030 | Global average PUE **1.17**; **690+ MW** power capacity harvested; 100% annual renewable electricity match; **25%** WUE reduction since 2022 (**0.27 L/kWh**); **14.2M m³** water replenished (surpassing global withdrawals); **92%** cloud hardware reuse/recycling; **2,100+ MT** UPS batteries recycled | Full granular Scope 1/2/3 tables are offloaded to a separate *Environmental Data Fact Sheet* rather than embedded in the main report; fewer concrete Scope 3 interim reduction targets in narrative sections |

### Key Analytical Findings

- **All three hyperscalers now provide comprehensive core infrastructure metrics, but report architecture creates sharp visibility gaps (Chart 1):** Once curated data-center and metrics pages are audited directly, **Amazon (3.00/3)** and **Google (3.00/3)** achieve full 3/3 completeness across all four infrastructure topics (Emissions, AI/PUE, Water, Circularity), while **Microsoft achieves 2.75/3** (3/3 on Energy/PUE, Water, and Circularity; 2/3 on Scope 1/2/3 Emissions inside its main narrative report). Microsoft's lower emissions score reflects a structural reporting choice rather than an absence of data: whereas Amazon (p. 46) and Google (p. 90) embed multi-year Scope 1/2/3 tables directly in their flagship reports, Microsoft presents an emissions chart (p. 30) and a Scope 3 percentage donut (p. 54) while delegating raw tables to its separate *Environmental Data Fact Sheet*.
- **Quantitative specificity does not require a dry tone, and narrative-heavy reports score much lower on automated metric density (Chart 2):** Google combined the **highest quantitative density (95.88 entities/1K words**, peaking at **165.4/1K** on its Scope 1/2/3 pages, pp. 70 & 90) with the **highest positive sentiment (26.84%)**—driven by strongly upbeat framing in its Executive Summary (`56.3%` `POSITIVE`, pp. 4, 5, 8) and Data Center Energy/AI pages (`45.0%` positive, pp. 15, 19, 72), contrasted against a `99.3%` neutral Carbon Footprint section (`0.6%` positive). Amazon was the **most neutral overall (9.08% positive)** while maintaining high quantitative density (**76.55 entities/1K words**, peaking at **120.2/1K** on pp. 7 & 46). Microsoft averaged **34.25 entities/1K words** (`12.70%` positive) because its flagship narrative report relies more heavily on prose case studies and visual callout charts than inline numeric tables.
- **Measurable commitments slightly outpace verified candor on setbacks across the board (Chart 3):** All three providers scored **2.25/3** on **Progress Evidence & Candor**, while Amazon and Microsoft edged out Google on **Commitment Measurability (2.50 vs. 2.25)**. Even though all three reports transparently disclose rising absolute emissions or energy loads (Amazon +16% YoY to 80.85 MMT CO₂e; Microsoft +25% YoY; Google +18% ambition-based emissions amid +37% electricity load growth), Bedrock consistently noted that section-level narratives emphasize achievements and future investments while providing thinner baselines or less systematic discussion of missed interim milestones.
- **Methodological & Scope Limitations:** Three caveats apply to automated document auditing: (1) **Reporting boundaries differ**—Amazon reports consolidated corporate totals (retail + logistics + AWS), Google reports Alphabet-wide metrics with SBTi-aligned "ambition-based" Scope 3 exclusions, and Microsoft splits narrative reporting from its external *Environmental Data Fact Sheet*; (2) **Chart OCR limitations**—on Microsoft p. 30, Textract linearized a stacked multi-year bar chart, causing Nova Lite to misattribute total-emissions chart labels (`20,290,000` and `13,772,000`) to Scope 1 and Scope 2 (reinforcing why human review of automated ESG extraction is necessary); and (3) **Single-model auditing**—scores were generated by `eu.amazon.nova-lite-v1:0`, and future work should cross-check inter-model agreement against `mistral.ministral-3-8b-instruct`.

## Conclusion

Major cloud providers now disclose core infrastructure metrics—including **fleet PUE (Google 1.09, Amazon 1.14, Microsoft 1.17)**, **data-center water efficiency and replenishment**, **hardware circularity rates**, and **Scope 1/2/3 trajectories**—far more comprehensively than headline skepticism suggests (Composite Scores: **Amazon 2.79/3**, **Google 2.75/3**, **Microsoft 2.62/3**). However, **consistency and comparability remain fragmented across providers**. Each company defines its reporting boundary differently (corporate-wide retail + cloud for Amazon, "ambition-based" Scope 3 exclusions for Google, and a split narrative report vs. external data fact sheet for Microsoft), forcing stakeholders to reconcile mismatched scopes, baselines, and metric units.

On communication style and accountability, all three hyperscalers back their 2030/2040 commitments with substantial quantitative evidence rather than empty slogans, yet **tone varies sharply by section**—shifting from promotional framing in executive summaries and AI-efficiency stories to strictly neutral reporting in emissions tables. Closing the remaining credibility gap requires harmonized cloud-only (infrastructure-isolated) Scope 1/2/3 disclosures, standardized hourly clean-energy accounting, and machine-readable tables embedded consistently alongside narrative claims.

## Costs

All AWS API calls ran in `eu-west-1` and were tracked automatically in the app's **Under the Hood** panel (final production run exported to [`data/aws_call_log.csv`](data/aws_call_log.csv)). Costs below cover **both** the final 29-page curated audit (93 successful calls) **and** an earlier 12-page prototype run (74 calls) plus initial setup and live S3 reload testing:

- **Amazon Comprehend** (72 total calls — 36 final run @ $0.1728 + 36 prototype run @ $0.1551 across `detect_sentiment`, `detect_entities`, and `detect_key_phrases`): **$0.3279**
- **Amazon Textract** (41 total pages — 29 final run @ $0.0435 + 12 prototype run @ $0.0180 via `detect_document_text` @ $0.0015/page): **$0.0615**
- **Amazon Bedrock** (29 total `converse` calls — 16 final run [3 `nova-micro` page-routing calls + 12 `nova-lite` rubric audits + 1 synthesis] @ $0.0040 + 13 prototype run @ $0.0025): **$0.0066**
- **Amazon S3** (25+ total calls — 12 final run `put_object` @ $0.0001 + prototype and live reload `list_buckets`/`put_object`/`list_objects_v2`/`get_object` calls @ $0.0001 + <1 MB storage): **$0.0001**
- **Initial Setup & Connectivity Testing Buffer** (login checks, IAM/S3 verification, error-handling tests): **~$0.0500**
- **Final Production Run Cost (`data/aws_call_log.csv`, 93 calls):** **$0.2204**
- **Total Estimated Cumulative AWS Spend (Development + All Runs, 167+ calls):** **~$0.45** *(well under the $5.00 budget)*

## AI Disclosure

Generative artificial intelligence (GenAI) was used in this work. I, the author, have reviewed and edited the content as needed and take full responsibility for the content, claims, and references. An overview of the use of GenAI is provided below.

- I used [Google Gemini](https://gemini.google.com/) to assist with writing, debugging, and refining the Python code (`streamlit_app.py` and `generate_charts.py`), troubleshooting AWS/Streamlit deployment steps, and editing the structure and clarity of this `README.md` (as permitted by the Homework 4 instructions). I tested the application locally and on Streamlit Community Cloud, verified the extracted data and page selections against the source PDFs, and edited the final text and code myself.
- I used **Amazon Bedrock** (`eu.amazon.nova-micro-v1:0` and `eu.amazon.nova-lite-v1:0`) programmatically via `boto3` as part of the project's core AWS analysis pipeline (TOC-guided page routing, 0–3 rubric scoring, and comparative synthesis), as documented in `## Method` and logged in `data/aws_call_log.csv`.
