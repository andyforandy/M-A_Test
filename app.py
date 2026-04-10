
import os
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional

import pandas as pd
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="Acquirer Identification Tool", layout="wide")

DEFAULT_TARGET = {
    "sector": "Healthcare Services",
    "deal_size": 200,
    "range_low": 150,
    "range_high": 300,
    "geography": "Any",
    "profile": "Mid-market, private, regional, strong EBITDA margins",
}

COLUMN_ALIASES = {
    "company": ["target_company / acquirer", "target_company/acquirer", "company", "acquirer", "buyer"],
    "sector": ["sector", "sector / sub_sector", "sector/sub_sector"],
    "sub_sector": ["sub_sector", "sub-sector"],
    "deal_size": ["deal_size_mm", "deal size", "enterprise_value", "ev"],
    "multiple": ["ev_ebitda_multiple", "ev_ebitda_multiple / ev_revenue_multiple", "multiple"],
    "margin": ["ebitda_margin_pct", "ebitda_margin_pct / revenue_growth_pct", "margin"],
    "growth": ["revenue_growth_pct", "growth"],
    "geography": ["geography", "region"],
    "acquirer_type": ["acquirer_type", "buyer_type"],
    "tags": ["strategic_rationale_tags", "rationale_tags", "tags"],
    "outcome": ["outcome", "status"],
    "deal_year": ["deal_year", "deal_year / deal_quarter", "year", "deal_quarter"],
}

WEIGHTS = {
    "sector_fit": 0.22,
    "subsector_fit": 0.08,
    "size_fit": 0.18,
    "valuation_fit": 0.12,
    "margin_fit": 0.08,
    "growth_fit": 0.06,
    "geography_fit": 0.08,
    "recency_fit": 0.06,
    "close_rate": 0.04,
    "outcome_penalty_fit": 0.05,
    "activity_fit": 0.03,
}

def init_state():
    if "feedback" not in st.session_state:
        st.session_state.feedback = {}
    if "latest_results" not in st.session_state:
        st.session_state.latest_results = {}

def find_col(df, logical_name):
    candidates = COLUMN_ALIASES[logical_name]
    lowered = {c.lower().strip(): c for c in df.columns}
    for candidate in candidates:
        key = candidate.lower().strip()
        if key in lowered:
            return lowered[key]
    return None

def normalize_columns(df):
    return {key: find_col(df, key) for key in COLUMN_ALIASES.keys()}

def preprocess(df):
    mapping = normalize_columns(df)
    required = ["company", "sector", "deal_size", "geography"]
    missing = [r for r in required if mapping[r] is None]
    if missing:
        raise ValueError(f"Missing required columns for: {missing}")

    work = df.copy()

    company_col = mapping["company"]
    sector_col = mapping["sector"]
    sub_sector_col = mapping["sub_sector"]
    deal_size_col = mapping["deal_size"]
    multiple_col = mapping["multiple"]
    margin_col = mapping["margin"]
    growth_col = mapping["growth"]
    geography_col = mapping["geography"]
    acquirer_type_col = mapping["acquirer_type"]
    tags_col = mapping["tags"]
    outcome_col = mapping["outcome"]
    deal_year_col = mapping["deal_year"]

    work["__company"] = work[company_col].astype(str).str.strip()
    work["__sector"] = work[sector_col].fillna("").astype(str).str.strip()
    work["__sub_sector"] = work[sub_sector_col].fillna("").astype(str).str.strip() if sub_sector_col else ""
    work["__deal_size"] = pd.to_numeric(work[deal_size_col], errors="coerce")
    work["__geography"] = work[geography_col].fillna("").astype(str).str.strip()
    work["__multiple"] = pd.to_numeric(work[multiple_col], errors="coerce") if multiple_col else pd.NA
    work["__margin"] = pd.to_numeric(work[margin_col], errors="coerce") if margin_col else pd.NA
    work["__growth"] = pd.to_numeric(work[growth_col], errors="coerce") if growth_col else pd.NA
    work["__acquirer_type"] = work[acquirer_type_col].fillna("Unknown").astype(str) if acquirer_type_col else "Unknown"
    work["__is_closed"] = work[outcome_col].astype(str).str.contains("Closed", case=False, na=False).astype(int) if outcome_col else 1
    work["__withdrawn"] = work[outcome_col].astype(str).str.contains("Withdrawn", case=False, na=False).astype(int) if outcome_col else 1
    work["__terminated"] = work[outcome_col].astype(str).str.contains("Terminated", case=False, na=False).astype(int) if outcome_col else 1
    work["__outcome"] = work[outcome_col].fillna("").astype(str).str.strip() if outcome_col else ""

    if deal_year_col:
        year_extract = work[deal_year_col].astype(str).str.extract(r"(\d{4})")[0]
        work["__deal_year"] = pd.to_numeric(year_extract, errors="coerce")
    else:
        work["__deal_year"] = pd.NA

    if tags_col:
        work["__tags"] = work[tags_col].fillna("").astype(str).apply(
            lambda x: [t.strip() for t in x.split("|") if t.strip()]
        )
    else:
        work["__tags"] = [[] for _ in range(len(work))]

    return work

def bounded_similarity(x, target, tolerance):
    if pd.isna(x) or target is None:
        return 0.5
    return max(0.001, 1.0 - abs(float(x) - float(target)) / float(tolerance))

def text_fit(series, target_value):
    if not target_value or str(target_value).lower() == "any":
        return 1.0
    return max(0.001, series.astype(str).str.lower().eq(str(target_value).lower()).mean())

def outcome_penalty_fit(sub, outcome_col):
    """
    Penalize acquirers with failed or incomplete deals.

    Returns a score in [0.001, 1.0]:
    - 1.0 = very clean execution history
    - lower values = more penalizing evidence
    """
    if outcome_col not in sub.columns:
        return 0.7  # neutral fallback if outcome detail is unavailable

    penalties = {
        "closed": 0.0,
        "pending": 0.25,
        "withdrawn": 0.6,
        "terminated": 0.8,
    }

    outcomes = sub[outcome_col].fillna("unknown").astype(str).str.lower().str.strip()
    avg_penalty = outcomes.map(lambda x: penalties.get(x, 0.4)).mean()

    return max(0.001, 1.0 - avg_penalty)

def build_evidence(df, acquirer, target):
    sub = df[df["__company"] == acquirer].copy()
    if sub.empty:
        return None

    current_year = pd.to_numeric(df["__deal_year"], errors="coerce").max()
    tags = [t for row in sub["__tags"] for t in row]
    tag_counts = Counter(tags).most_common(5)

    evidence = {
        "acquirer": acquirer,
        "total_deals": int(len(sub)),
        "target_sector_deals": int(
            sub["__sector"].astype(str).str.lower().eq(target["sector"].lower()).sum()
        ) if target["sector"].lower() != "any" else int(len(sub)),
        "target_subsector_deals": int(
            sub["__sub_sector"].astype(str).str.lower().eq(target.get("sub_sector", "Any").lower()).sum()
        ) if target.get("sub_sector", "Any").lower() != "any" else int(len(sub)),
        "target_geography_deals": int(
            sub["__geography"].astype(str).str.lower().eq(target["geography"].lower()).sum()
        ) if target["geography"].lower() != "any" else int(len(sub)),
        "deals_in_size_range": int(
            sub["__deal_size"].between(target["range_low"], target["range_high"], inclusive="both").sum()
        ),
        "recent_deals_since_2021": int(
            (pd.to_numeric(sub["__deal_year"], errors="coerce") >= 2021).fillna(False).sum()
        ),
        "closed_deals": int(sub["__is_closed"].sum()),
        "withdrawn_deals": int(sub["__withdrawn"].sum()),
        "terminated_deals": int(sub["__terminated"].sum()),
        "median_deal_size_mm": None if pd.isna(sub["__deal_size"].median()) else round(float(sub["__deal_size"].median()), 1),
        "median_multiple": None if pd.isna(sub["__multiple"].median()) else round(float(sub["__multiple"].median()), 1),
        "median_margin_pct": None if pd.isna(sub["__margin"].median()) else round(float(sub["__margin"].median()), 1),
        "median_growth_pct": None if pd.isna(sub["__growth"].median()) else round(float(sub["__growth"].median()), 1),
        "acquirer_type": sub["__acquirer_type"].mode().iloc[0] if not sub["__acquirer_type"].mode().empty else "Unknown",
        "top_rationale_tags": tag_counts,
        "sector_breakdown": sub["__sector"].value_counts().head(5).to_dict(),
        "geography_breakdown": sub["__geography"].value_counts().head(5).to_dict(),
    }

    evidence["sector_fit"] = text_fit(sub["__sector"], target["sector"])
    evidence["subsector_fit"] = text_fit(sub["__sub_sector"], target.get("sub_sector", "Any"))
    evidence["size_fit"] = bounded_similarity(
        sub["__deal_size"].median(),
        target["deal_size"],
        tolerance=max(50.0, target["deal_size"])
    )
    evidence["valuation_fit"] = bounded_similarity(
        sub["__multiple"].median(),
        target.get("target_multiple"),
        tolerance=8.0
    ) if target.get("target_multiple") is not None else 0.6
    evidence["margin_fit"] = bounded_similarity(
        sub["__margin"].median(),
        target.get("target_margin"),
        tolerance=12.0
    ) if target.get("target_margin") is not None else 0.6
    evidence["growth_fit"] = bounded_similarity(
        sub["__growth"].median(),
        target.get("target_growth"),
        tolerance=12.0
    ) if target.get("target_growth") is not None else 0.6
    evidence["geography_fit"] = text_fit(sub["__geography"], target["geography"])
    evidence["recency_fit"] = bounded_similarity(
        sub["__deal_year"].median(),
        current_year,
        tolerance=6.0
    )
    evidence["close_rate"] = max(0.001, float(sub["__is_closed"].mean()))
    evidence["outcome_penalty_fit"] = outcome_penalty_fit(sub, outcome_col="__outcome")
    evidence["activity_fit"] = min(1.0, len(sub) / 8.0)

    return evidence


def _build_evidence_(df, acquirer, target):
    sub = df[df["__company"] == acquirer].copy()
    if sub.empty:
        return None

    current_year = pd.to_numeric(df["__deal_year"], errors="coerce").max()
    tags = [t for row in sub["__tags"] for t in row]
    tag_counts = Counter(tags).most_common(5)

    evidence = {
        "acquirer": acquirer,
        "total_deals": int(len(sub)),
        "target_sector_deals": int(sub["__sector"].astype(str).str.lower().eq(target["sector"].lower()).sum()) if target["sector"].lower() != "any" else int(len(sub)),
        "target_subsector_deals": int(sub["__sub_sector"].astype(str).str.lower().eq(target.get("sub_sector", "Any").lower()).sum()) if target.get("sub_sector", "Any").lower() != "any" else int(len(sub)),
        "target_geography_deals": int(sub["__geography"].astype(str).str.lower().eq(target["geography"].lower()).sum()) if target["geography"].lower() != "any" else int(len(sub)),
        "deals_in_size_range": int(sub["__deal_size"].between(target["range_low"], target["range_high"], inclusive="both").sum()),
        "recent_deals_since_2021": int((pd.to_numeric(sub["__deal_year"], errors="coerce") >= 2021).fillna(False).sum()),
        "closed_deals": int(sub["__is_closed"].sum()),
        "median_deal_size_mm": None if pd.isna(sub["__deal_size"].median()) else round(float(sub["__deal_size"].median()), 1),
        "median_multiple": None if pd.isna(sub["__multiple"].median()) else round(float(sub["__multiple"].median()), 1),
        "median_margin_pct": None if pd.isna(sub["__margin"].median()) else round(float(sub["__margin"].median()), 1),
        "median_growth_pct": None if pd.isna(sub["__growth"].median()) else round(float(sub["__growth"].median()), 1),
        "acquirer_type": sub["__acquirer_type"].mode().iloc[0] if not sub["__acquirer_type"].mode().empty else "Unknown",
        "top_rationale_tags": tag_counts,
        "sector_breakdown": sub["__sector"].value_counts().head(5).to_dict(),
        "geography_breakdown": sub["__geography"].value_counts().head(5).to_dict(),
    }

    evidence["sector_fit"] = text_fit(sub["__sector"], target["sector"])
    evidence["subsector_fit"] = text_fit(sub["__sub_sector"], target.get("sub_sector", "Any"))
    evidence["size_fit"] = bounded_similarity(sub["__deal_size"].median(), target["deal_size"], tolerance=max(50.0, target["deal_size"]))
    evidence["valuation_fit"] = bounded_similarity(sub["__multiple"].median(), target.get("target_multiple"), tolerance=8.0) if target.get("target_multiple") is not None else 0.6
    evidence["margin_fit"] = bounded_similarity(sub["__margin"].median(), target.get("target_margin"), tolerance=12.0) if target.get("target_margin") is not None else 0.6
    evidence["growth_fit"] = bounded_similarity(sub["__growth"].median(), target.get("target_growth"), tolerance=12.0) if target.get("target_growth") is not None else 0.6
    evidence["geography_fit"] = text_fit(sub["__geography"], target["geography"])
    evidence["recency_fit"] = bounded_similarity(sub["__deal_year"].median(), current_year, tolerance=6.0)
    evidence["close_rate"] = max(0.001, float(sub["__is_closed"].mean()))
    evidence["activity_fit"] = min(1.0, len(sub) / 8.0)

    return evidence

def weighted_geometric_mean(e, weights):
    import math
    total = 0.0
    for key, weight in weights.items():
        value = max(0.001, min(1.0, float(e.get(key, 0.5))))
        total += weight * math.log(value)
    return round(float(math.exp(total)), 4)

def weighted_linear_score(e, weights):
    total_weight = sum(weights.values())
    score = 0.0
    for key, weight in weights.items():
        value = max(0.0, min(1.0, float(e.get(key, 0.5))))
        score += weight * value
    return round(float(score / total_weight), 4)

def compute_rank_score(e, weights, ranker_type):
    if ranker_type == "Weighted geometric mean":
        return weighted_geometric_mean(e, weights)
    return weighted_linear_score(e, weights)

def conviction_label(e):
    if e["sector_fit"] >= 0.8 and e["size_fit"] >= 0.75 and e["close_rate"] >= 0.75:
        return "High"
    if e["sector_fit"] >= 0.5 and e["size_fit"] >= 0.5:
        return "Medium"
    return "Low"

def apply_feedback_adjustment(score, target_name, acquirer):
    fb = st.session_state.feedback.get((target_name, acquirer))
    if not fb:
        return score
    if fb["relevant"] is False:
        return round(score * 0.55, 4)
    if fb["relevant"] is True:
        return round(min(1.0, score * 1.08), 4)
    return score

def make_supporting_signals(e, target):
    signals = [
        f'{e["total_deals"]} total precedent deals in the dataset',
        f'{e["target_sector_deals"]} deals in sector "{target["sector"]}"',
        f'{e["deals_in_size_range"]} deals in the ${target["range_low"]}-{target["range_high"]}M range',
        f'{e["recent_deals_since_2021"]} deals since 2021',
    ]
    if str(target["geography"]).lower() != "any":
        signals.append(f'{e["target_geography_deals"]} deals in geography "{target["geography"]}"')
    if e["median_deal_size_mm"] is not None:
        signals.append(f'Median deal size of ${e["median_deal_size_mm"]}M')
    if e["median_multiple"] is not None:
        signals.append(f'Median transaction multiple of {e["median_multiple"]}x')
    if e["top_rationale_tags"]:
        top_tags = ", ".join([f"{tag} ({count}x)" for tag, count in e["top_rationale_tags"][:3]])
        signals.append(f"Most common rationale tags: {top_tags}")
    return signals

def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)

def generate_rationale_llm(client, evidence, target, model_name):
    prompt = f"""
You are a senior M&A banker preparing acquirer rationale for a managing director.

Write a distinct, data-backed rationale for this specific acquirer.

Strict rules:
- Use only the evidence provided below.
- Include at least 4 concrete facts or counts from the evidence.
- You MUST explicitly reference execution history:
    - number of closed deals
    - number of withdrawn deals
    - number of terminated deals
- If withdrawn or terminated deals exist, incorporate them into Risk Flags and Conviction Level.
- Do not use generic language that could apply to any buyer.
- Call out uncertainty where evidence is thin.

Use this structure exactly:

1. Acquirer Overview:
   Who they are: size, strategic priorities, recent M&A activity implied by the dataset

2. Strategic Fit Thesis:
   Why this target makes sense for this acquirer specifically—grounded in the data

3. Precedent Activity:
   Relevant prior transactions from the dataset: sector, size, deal type, multiples

4. Valuation Context:
   Relevant EV/EBITDA and EV/Revenue comps from comparable closed deals in the CSV

5. Risk Flags:
   Include at least 2 risks.
   You MUST include execution-related risk if withdrawn or terminated deals are present.

6. Conviction Level:
   High / Medium / Low with 1-2 sentence rationale tied to data signals, including execution quality.

Target profile:
{json.dumps(target, indent=2)}

Acquirer evidence:
{json.dumps(evidence, indent=2)}
"""
    res = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    return res.choices[0].message.content.strip()

def generate_rationale_fallback(evidence, target):
    top_tags = ", ".join([f"{tag} ({count}x)" for tag, count in evidence["top_rationale_tags"][:3]]) if evidence["top_rationale_tags"] else "No dominant rationale tags available"
    return f"""1. Investment thesis

{evidence["acquirer"]} screens as a plausible buyer for a {target["sector"]} target because it shows repeat activity in the target sector, evidence in the requested size band, and a precedent record that can be explained with transaction-level facts rather than generic fit.

2. Supporting evidence

- {evidence["target_sector_deals"]} precedent deals in the target sector
- {evidence["deals_in_size_range"]} deals in the ${target["range_low"]}-{target["range_high"]}M EV range
- {evidence["recent_deals_since_2021"]} deals since 2021
- {evidence["closed_deals"]} closed deals in the dataset
- Median deal size: ${evidence["median_deal_size_mm"]}M
- Median multiple: {evidence["median_multiple"]}x
- Typical rationale tags: {top_tags}

3. Risks / watchouts

This remains a precedent-based screen. It does not incorporate current buyer capacity, banker-specific knowledge, sponsor relationships, or live strategic priorities.
- {evidence["withdrawn_deal"]} withdrawn deals in the dataset
- {evidence["terminated_deal"]} erminated deals in the dataset

4. Bottom line

Based on the current target definition, {evidence["acquirer"]} looks like a {conviction_label(evidence).lower()}-to-medium conviction candidate with explainable precedent support."""

def analyze_target(df, target, top_n, use_llm, model_name, target_name, ranker_type):
    work = preprocess(df)
    acquirers = work["__company"].dropna().unique().tolist()

    evidence_list = []
    for acquirer in acquirers:
        e = build_evidence(work, acquirer, target)
        if not e:
            continue
        e["score_base"] = compute_rank_score(e, WEIGHTS, ranker_type)
        e["score"] = apply_feedback_adjustment(e["score_base"], target_name, acquirer)
        e["conviction"] = conviction_label(e)
        e["supporting_signals"] = make_supporting_signals(e, target)
        evidence_list.append(e)

    top = sorted(evidence_list, key=lambda x: x["score"], reverse=True)[:top_n]
    client = get_openai_client() if use_llm else None

    def enrich(e):
        if client:
            try:
                e["rationale"] = generate_rationale_llm(client, e, target, model_name)
            except Exception as exc:
                print(exc)
                e["rationale"] = generate_rationale_fallback(e, target) + f"\n\nFallback reason: {exc}"
        else:
            e["rationale"] = generate_rationale_fallback(e, target)
        return e

    with ThreadPoolExecutor(max_workers=min(5, max(1, len(top)))) as ex:
        results = list(ex.map(enrich, top))

    return pd.DataFrame(results)

def make_download_df(results_df):
    cols = [
        "acquirer", "score", "score_base", "conviction", "total_deals", "target_sector_deals",
        "target_geography_deals", "deals_in_size_range", "recent_deals_since_2021",
        "median_deal_size_mm", "median_multiple", "acquirer_type", "rationale"
    ]
    existing = [c for c in cols if c in results_df.columns]
    return results_df[existing].copy()

def render_target_inputs(prefix, defaults):
    st.markdown(f"**{prefix} target profile**")
    c1, c2, c3 = st.columns(3)
    sector = c1.text_input(f"{prefix} sector", value=defaults["sector"], key=f"{prefix}_sector")
    sub_sector = c2.text_input(f"{prefix} sub-sector", value="Any", key=f"{prefix}_sub_sector")
    geography = c3.text_input(f"{prefix} geography", value=defaults["geography"], key=f"{prefix}_geo")

    c4, c5, c6 = st.columns(3)
    deal_size = c4.number_input(f"{prefix} target EV ($M)", value=float(defaults["deal_size"]), step=10.0, key=f"{prefix}_ev")
    range_low = c5.number_input(f"{prefix} lower EV bound ($M)", value=float(defaults["range_low"]), step=10.0, key=f"{prefix}_low")
    range_high = c6.number_input(f"{prefix} upper EV bound ($M)", value=float(defaults["range_high"]), step=10.0, key=f"{prefix}_high")

    c7, c8, c9 = st.columns(3)
    target_multiple = c7.number_input(f"{prefix} target EV/EBITDA", value=13.0, step=0.5, key=f"{prefix}_multiple")
    target_margin = c8.number_input(f"{prefix} target EBITDA margin %", value=20.0, step=1.0, key=f"{prefix}_margin")
    target_growth = c9.number_input(f"{prefix} target revenue growth %", value=10.0, step=1.0, key=f"{prefix}_growth")

    profile = st.text_area(f"{prefix} qualitative profile", value=defaults["profile"], height=80, key=f"{prefix}_profile")

    return {
        "sector": sector,
        "sub_sector": sub_sector,
        "deal_size": deal_size,
        "range_low": range_low,
        "range_high": range_high,
        "geography": geography,
        "profile": profile,
        "target_multiple": target_multiple,
        "target_margin": target_margin,
        "target_growth": target_growth,
    }

def feedback_widget(target_name, acquirer):
    key = (target_name, acquirer)
    fb = st.session_state.feedback.get(key, {"relevant": None, "note": ""})
    c1, c2 = st.columns([1, 2])
    selection = c1.radio(
        "Feedback",
        options=["No feedback", "Relevant", "Irrelevant"],
        index=0 if fb["relevant"] is None else (1 if fb["relevant"] else 2),
        key=f"fb_{target_name}_{acquirer}",
        horizontal=True,
        label_visibility="collapsed",
    )
    note = c2.text_input(
        "Optional note",
        value=fb.get("note", ""),
        key=f"fb_note_{target_name}_{acquirer}",
        label_visibility="collapsed",
        placeholder="Optional note for why this buyer is or is not relevant",
    )
    if selection == "Relevant":
        st.session_state.feedback[key] = {"relevant": True, "note": note}
    elif selection == "Irrelevant":
        st.session_state.feedback[key] = {"relevant": False, "note": note}
    else:
        st.session_state.feedback.pop(key, None)

def render_results(results_df, target_name):
    show_cols = ["acquirer", "score", "score_base", "conviction", "total_deals", "target_sector_deals", "target_geography_deals", "deals_in_size_range", "recent_deals_since_2021", "median_deal_size_mm", "median_multiple", "acquirer_type"]
    existing = [c for c in show_cols if c in results_df.columns]
    st.dataframe(results_df[existing], use_container_width=True)

    csv_bytes = make_download_df(results_df).to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download {target_name} results CSV",
        data=csv_bytes,
        file_name=f"{target_name.lower().replace(' ', '_')}_acquirer_results.csv",
        mime="text/csv",
    )

    st.subheader(f"{target_name} banker-ready rationale")
    for idx, row in results_df.iterrows():
        with st.container(border=True):
            h1, h2, h3 = st.columns([4, 1, 1])
            h1.markdown(f"### {idx + 1}. {row['acquirer']}")
            h2.metric("Score", row["score"])
            h3.metric("Conviction", row["conviction"])

            st.markdown("**Supporting signals**")
            for sig in row["supporting_signals"]:
                st.markdown(f"- {sig}")

            st.markdown("**Rationale**")
            st.markdown(row["rationale"])

            st.markdown("**Feedback loop**")
            feedback_widget(target_name, row["acquirer"])

init_state()

st.title("Acquirer Identification Tool")
st.caption("Arbitrary target profiles, side-by-side comparison mode, feedback-adjusted ranking, and selectable geometric-mean ranking")

with st.sidebar:
    st.header("Run settings")
    mode = st.radio("Mode", options=["Single target", "Compare two targets"])
    ranker_type = st.radio("Ranker", options=["Weighted geometric mean", "Weighted linear score"])
    top_n = st.slider("Number of acquirers", min_value=5, max_value=15, value=10)
    use_llm = st.toggle("Use LLM for rationale generation", value=True)
    model_name = st.text_input("Model name", value=os.getenv("OPENAI_MODEL", "gpt-4o"))

    st.header("Rank Score Weights")
    st.caption("The weights reflect a funnel: sector and size define feasibility, economic metrics define attractiveness, and contextual + execution signals refine prioritization.")
    list_as_markdown = "\n".join([f"- {k} : {v}" for k,v in WEIGHTS.items()])
    st.markdown(list_as_markdown)

uploaded = st.file_uploader("Upload deals CSV", type=["csv"])

with st.expander("Expected CSV schema"):
    st.write(list(COLUMN_ALIASES.keys()))

if uploaded:
    df = pd.read_csv(uploaded)
    st.subheader("Input preview")
    st.dataframe(df.head(15), use_container_width=True)

    if mode == "Single target":
        target = render_target_inputs("Primary", DEFAULT_TARGET)
        if st.button("Run single-target analysis", type="primary"):
            with st.spinner("Analyzing target..."):
                st.session_state.latest_results["Primary"] = analyze_target(df, target, top_n, use_llm, model_name, "Primary", ranker_type)
        if "Primary" in st.session_state.latest_results:
            render_results(st.session_state.latest_results["Primary"], "Primary")
            if st.button("Re-rank using saved feedback", key="rerank_primary"):
                with st.spinner("Re-ranking with feedback adjustments..."):
                    st.session_state.latest_results["Primary"] = analyze_target(df, target, top_n, use_llm, model_name, "Primary", ranker_type)
                st.rerun()

    else:
        left_col, right_col = st.columns(2)
        with left_col:
            target_a = render_target_inputs("Target A", DEFAULT_TARGET)
        with right_col:
            defaults_b = DEFAULT_TARGET.copy()
            defaults_b["sector"] = "Health IT"
            defaults_b["deal_size"] = 150
            defaults_b["range_low"] = 100
            defaults_b["range_high"] = 250
            target_b = render_target_inputs("Target B", defaults_b)

        if st.button("Run comparison analysis", type="primary"):
            with st.spinner("Analyzing both targets..."):
                st.session_state.latest_results["Target A"] = analyze_target(df, target_a, top_n, use_llm, model_name, "Target A", ranker_type)
                st.session_state.latest_results["Target B"] = analyze_target(df, target_b, top_n, use_llm, model_name, "Target B", ranker_type)

        if "Target A" in st.session_state.latest_results and "Target B" in st.session_state.latest_results:
            st.subheader("Side-by-side ranking comparison")

            left, right = st.columns(2)
            with left:
                st.markdown("## Target A")
                render_results(st.session_state.latest_results["Target A"], "Target A")
            with right:
                st.markdown("## Target B")
                render_results(st.session_state.latest_results["Target B"], "Target B")

            a_df = st.session_state.latest_results["Target A"][["acquirer", "score", "conviction"]].rename(columns={"score": "score_a", "conviction": "conviction_a"})
            b_df = st.session_state.latest_results["Target B"][["acquirer", "score", "conviction"]].rename(columns={"score": "score_b", "conviction": "conviction_b"})
            compare_df = a_df.merge(b_df, on="acquirer", how="outer")
            compare_df["score_delta"] = compare_df["score_a"].fillna(0) - compare_df["score_b"].fillna(0)

            st.subheader("Combined comparison table")
            st.dataframe(compare_df.sort_values("score_delta", ascending=False), use_container_width=True)

            if st.button("Re-rank both targets using saved feedback", key="rerank_compare"):
                with st.spinner("Re-ranking both targets with feedback adjustments..."):
                    st.session_state.latest_results["Target A"] = analyze_target(df, target_a, top_n, use_llm, model_name, "Target A", ranker_type)
                    st.session_state.latest_results["Target B"] = analyze_target(df, target_b, top_n, use_llm, model_name, "Target B", ranker_type)
                st.rerun()
else:
    st.info("Upload a CSV to begin.")
