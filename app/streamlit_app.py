import json

import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()

IN_FAVOR_PROMPT = """You are an expert policy analyst and debate strategist.

Your task is to generate the strongest possible arguments SUPPORTING the position presented in the article below.

Instructions:

* Identify the central thesis of the article.
* Construct arguments that logically support the thesis.
* Use evidence-based reasoning whenever possible.
* Strengthen weak points in the article if necessary ("steelman" the argument).
* Avoid emotional language and ideological slogans.
* Focus on causal reasoning, incentives, historical examples, economic impacts, ethical reasoning, and societal implications where relevant.
* Explicitly state assumptions behind each argument.
* Prioritize analytical depth over persuasion style.

Return the output in the following JSON structure:

{{
"main_thesis": "",
"supporting_arguments": [
{{
"title": "",
"argument": "",
"supporting_logic": "",
"assumptions": [],
"potential_evidence_needed": []
}}
],
"strongest_point": "",
"strategic_advantage_of_position": ""
}}

Article:
{article_text}
"""

IN_OPPOSITION_PROMPT = """You are an expert critical analyst tasked with rigorously evaluating weaknesses in the argument presented in the article below.

Your task is to generate the strongest possible arguments OPPOSING the article's position.

Instructions:

* Identify weaknesses in logic, assumptions, or evidence.
* Challenge causal claims where evidence may be insufficient.
* Identify missing perspectives or ignored stakeholders.
* Detect possible bias, oversimplification, or misleading framing.
* Present counterarguments that a highly intelligent opponent would make.
* Avoid emotional attacks or political slogans.
* Focus on analytical rigor and adversarial reasoning.
* Where appropriate, include economic, ethical, scientific, historical, or geopolitical counterpoints.

Return the output in the following JSON structure:

{{
"main_claim_being_challenged": "",
"counter_arguments": [
{{
"title": "",
"counter_argument": "",
"logical_weakness_targeted": "",
"hidden_assumptions": [],
"missing_evidence": [],
"alternative_interpretation": ""
}}
],
"most_vulnerable_claim": "",
"overall_critique_summary": ""
}}

Article:
{article_text}
"""


@st.cache_resource
def get_llm():
    return ChatOllama(temperature=0, model="qwen2.5:14b")


def run_analysis(article_text):
    llm = get_llm()
    favor_chain = PromptTemplate(input_variables=["article_text"], template=IN_FAVOR_PROMPT) | llm
    opposition_chain = PromptTemplate(input_variables=["article_text"], template=IN_OPPOSITION_PROMPT) | llm
    favor = favor_chain.invoke({"article_text": article_text})
    opposition = opposition_chain.invoke({"article_text": article_text})
    return favor.content, opposition.content


def parse_json(text):
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])
    except Exception:
        pass
    return None


def toggle_section(name):
    current = st.session_state.get("open_section")
    st.session_state["open_section"] = None if current == name else name


# --- Page config ---
st.set_page_config(page_title="ArgumentLens", layout="centered")
st.title("ArgumentLens")

# --- Input ---
article_input = st.text_area(
    "Paste article text",
    placeholder="Paste a news article here...",
    height=220,
)

if st.button("Run ArgumentLens", type="primary"):
    if not article_input.strip():
        st.warning("Please paste an article before running.")
    else:
        with st.spinner("Analyzing..."):
            favor_raw, opposition_raw = run_analysis(article_input)
        st.session_state["article"] = article_input
        st.session_state["favor_raw"] = favor_raw
        st.session_state["opposition_raw"] = opposition_raw
        st.session_state["open_section"] = None

# --- Results ---
if "article" in st.session_state:
    st.divider()
    st.subheader("Article")
    st.write(st.session_state["article"])

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.button(
            "Supporting Arguments",
            use_container_width=True,
            on_click=toggle_section,
            args=("favor",),
        )
    with col2:
        st.button(
            "Opposing Arguments",
            use_container_width=True,
            on_click=toggle_section,
            args=("opposition",),
        )

    open_section = st.session_state.get("open_section")

    if open_section == "favor":
        data = parse_json(st.session_state["favor_raw"])
        if data:
            if data.get("main_thesis"):
                st.info(f"**Main thesis:** {data['main_thesis']}")
            for arg in data.get("supporting_arguments", []):
                with st.container(border=True):
                    st.markdown(f"**{arg.get('title', '')}**")
                    st.write(arg.get("argument", ""))
                    if arg.get("supporting_logic"):
                        st.caption(f"Logic: {arg['supporting_logic']}")
            if data.get("strongest_point"):
                st.success(f"**Strongest point:** {data['strongest_point']}")
        else:
            st.write(st.session_state["favor_raw"])

    elif open_section == "opposition":
        data = parse_json(st.session_state["opposition_raw"])
        if data:
            if data.get("main_claim_being_challenged"):
                st.info(f"**Claim challenged:** {data['main_claim_being_challenged']}")
            for arg in data.get("counter_arguments", []):
                with st.container(border=True):
                    st.markdown(f"**{arg.get('title', '')}**")
                    st.write(arg.get("counter_argument", ""))
                    if arg.get("logical_weakness_targeted"):
                        st.caption(f"Weakness targeted: {arg['logical_weakness_targeted']}")
            if data.get("overall_critique_summary"):
                st.warning(f"**Overall critique:** {data['overall_critique_summary']}")
        else:
            st.write(st.session_state["opposition_raw"])
