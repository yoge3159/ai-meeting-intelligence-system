import json
import os
import re
from datetime import date, timedelta
from typing import List, Literal, Optional, Union

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()


# =========================================================
# STEP 1: PYDANTIC SCHEMAS (Structured Output Contracts)
# =========================================================
class MeetingSummary(BaseModel):
    meeting_name: str = Field(description="Concise title or name of the meeting")
    participants: List[str] = Field(description="People who participated in the meeting")
    main_topics: List[str] = Field(description="Main topics discussed")
    key_discussion_points: List[str] = Field(description="Important discussion points")
    summary: str = Field(description="Clear, concise summary of what happened in the meeting")


class ActionItem(BaseModel):
    task_description: str = Field(description="Clear description of the task to be completed")
    owner_name: Optional[str] = Field(
        default=None,
        description="Name of the responsible employee from the transcript, or null if unassigned",
    )
    original_deadline: Optional[str] = Field(
        default=None,
        description="Exact deadline phrase mentioned in the transcript, or null if none",
    )
    timestamp: str = Field(description="Transcript timestamp where the task was assigned (e.g., '04:10')")
    supporting_evidence: str = Field(description="Direct quote from the transcript proving the task")
    assignment_status: Literal["Confirmed", "Tentative", "Unassigned"] = Field(
        description="Confirmed if clearly agreed/assigned, Tentative if uncertain, Unassigned if no owner"
    )


class ActionItemList(BaseModel):
    items: List[ActionItem]


class TaskClassification(BaseModel):
    priority: Literal["High", "Medium", "Low", "Needs Review"] = Field(
        description="Business and operational importance of the task"
    )
    urgency: Literal["Critical", "High", "Medium", "Low", "Needs Review"] = Field(
        description="Time sensitivity and immediate attention required"
    )
    rationale: str = Field(
        description="Short explanation considering business impact, operational impact, deadlines, security, and dependencies"
    )


class EvidenceItem(BaseModel):
    description: str = Field(description="Clear statement of the decision, risk, dependency, or open question")
    timestamp: Optional[str] = Field(default=None, description="Relevant transcript timestamp if available")
    supporting_evidence: str = Field(description="Verbatim quote from the transcript supporting this item")


class MeetingIntelligence(BaseModel):
    decisions: List[EvidenceItem] = Field(default_factory=list, description="Important decisions agreed upon")
    risks: List[EvidenceItem] = Field(default_factory=list, description="Potential risks or technical/operational problems")
    dependencies: List[EvidenceItem] = Field(default_factory=list, description="Tasks blocked by or dependent on other work")
    open_questions: List[EvidenceItem] = Field(default_factory=list, description="Unresolved questions left unanswered")


# =========================================================
# STEP 2: BUILD LANGCHAIN CHAINS (Prompt | LLM | Parser)
# =========================================================
def build_chains(llm):
    # Chain 1: Meeting Analysis & Summary (Component 1)
    summary_parser = PydanticOutputParser(pydantic_object=MeetingSummary)
    summary_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Read the meeting transcript carefully and create a structured summary. "
            "Do not invent facts not present in the transcript.\n\n{format_instructions}",
        ),
        ("human", "Source File: {filename}\n\nTranscript:\n{transcript}"),
    ]).partial(format_instructions=summary_parser.get_format_instructions())
    summary_chain = summary_prompt | llm | summary_parser

    # Chain 2: Action Item Extraction (Component 2)
    action_parser = PydanticOutputParser(pydantic_object=ActionItemList)
    action_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Extract only genuine action items from the transcript (ignore casual suggestions or general discussion).\n"
            "Rules:\n"
            "- Mark assignment_status as 'Confirmed' if clearly agreed/assigned, 'Tentative' if uncertain/conditional, or 'Unassigned' if no owner.\n"
            "- If no owner is stated, set owner_name to null.\n"
            "- Keep the exact original deadline phrase (e.g., 'Tomorrow EOD', 'Next Friday') or set to null. Never invent deadlines.\n"
            "- Capture the exact timestamp and verbatim supporting quote.\n\n{format_instructions}",
        ),
        ("human", "Transcript:\n{transcript}"),
    ]).partial(format_instructions=action_parser.get_format_instructions())
    action_chain = action_prompt | llm | action_parser

    # Chain 3: Priority & Urgency Classification (Component 5)
    classify_parser = PydanticOutputParser(pydantic_object=TaskClassification)
    classify_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Classify the action item's Priority and Urgency separately.\n"
            "Consider: business impact, operational impact, deadlines, security implications, dependencies, and meeting context.\n"
            "Note: Priority (importance) and Urgency (time sensitivity) are different—a task can be High Priority without Critical Urgency.\n"
            "If context is insufficient to classify confidently, choose 'Needs Review'.\n\n{format_instructions}",
        ),
        (
            "human",
            "Meeting Summary: {summary}\n"
            "Task: {task}\n"
            "Assignment Status: {status}\n"
            "Original Deadline: {original_deadline}\n"
            "Resolved Deadline: {resolved_deadline}",
        ),
    ]).partial(format_instructions=classify_parser.get_format_instructions())
    classify_chain = classify_prompt | llm | classify_parser

    # Chain 4: Decisions, Risks, Dependencies & Open Questions (Component 6)
    intel_parser = PydanticOutputParser(pydantic_object=MeetingIntelligence)
    intel_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Extract non-task intelligence from the transcript into four strictly separate categories:\n"
            "1. Decisions: Final choices or agreements made by the team.\n"
            "2. Risks: Potential technical, operational, security, or schedule problems.\n"
            "3. Dependencies: Work items blocked by or dependent on other tasks/teams.\n"
            "4. Open Questions: Questions or issues left unresolved after the meeting.\n"
            "Keep these separate from action items. Include timestamp and verbatim quote for every item.\n\n{format_instructions}",
        ),
        ("human", "Transcript:\n{transcript}"),
    ]).partial(format_instructions=intel_parser.get_format_instructions())
    intel_chain = intel_prompt | llm | intel_parser

    return summary_chain, action_chain, classify_chain, intel_chain


# =========================================================
# STEP 3: DETERMINISTIC PYTHON OPERATIONS (Components 3 & 4)
# =========================================================
def normalize_people_directory(people_data: Union[list, dict]) -> list:
    if isinstance(people_data, list):
        return people_data
    if isinstance(people_data, dict):
        for val in people_data.values():
            if isinstance(val, list):
                return val
    return []


def lookup_employee(owner_name: Optional[str], directory: list) -> dict:
    """Component 3: Match transcript name against people.json using Python lookups."""
    if not owner_name or not owner_name.strip():
        return {"full_name": "Unassigned", "email": "N/A", "role": "N/A"}

    query = owner_name.strip().lower()
    exact_matches = []
    first_name_matches = []

    for emp in directory:
        full_name = str(emp.get("name", "")).strip()
        full_lower = full_name.lower()
        first_word = full_lower.split()[0] if full_lower else ""

        if query == full_lower:
            exact_matches.append(emp)
        elif query == first_word:
            first_name_matches.append(emp)

    matches = exact_matches if exact_matches else first_name_matches

    if len(matches) == 1:
        person = matches[0]
        return {
            "full_name": person.get("name", owner_name),
            "email": person.get("email", "Missing"),
            "role": person.get("role", "Missing"),
        }

    # Unknown or duplicate first names are flagged rather than guessed
    return {
        "full_name": f"{owner_name} (Flagged for Review)",
        "email": "Flagged for Review",
        "role": "Flagged for Review",
    }


WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def resolve_deadline(deadline_expr: Optional[str], ref_date: date) -> str:
    """Component 4: Resolve relative deadline expressions into calendar dates."""
    if not deadline_expr or not deadline_expr.strip():
        return "Unspecified"

    clean = re.sub(
        r"\b(eod|end of day|cob|close of business|morning|afternoon|evening)\b",
        "",
        deadline_expr.lower(),
    ).strip()
    clean = re.sub(r"\s+", " ", clean)

    if clean in ("today", "tonight"):
        return ref_date.strftime("%d %B %Y")
    if clean == "tomorrow":
        return (ref_date + timedelta(days=1)).strftime("%d %B %Y")
    if clean in ("end of this week", "end of week", "this week", "eow"):
        days_until_friday = (4 - ref_date.weekday()) % 7
        return (ref_date + timedelta(days=days_until_friday)).strftime("%d %B %Y")
    if clean in ("end of next week", "next week"):
        days_until_friday = (4 - ref_date.weekday()) % 7
        return (ref_date + timedelta(days=days_until_friday + 7)).strftime("%d %B %Y")

    match = re.match(
        r"^(?:by\s+|on\s+)?(this\s+|next\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)$",
        clean,
    )
    if match:
        modifier = (match.group(1) or "").strip()
        target_day = WEEKDAYS[match.group(2)]
        days_ahead = (target_day - ref_date.weekday()) % 7

        if modifier == "next":
            days_ahead = days_ahead + 7 if days_ahead > 0 else 7
        elif days_ahead == 0 and modifier != "this":
            days_ahead = 7

        return (ref_date + timedelta(days=days_ahead)).strftime("%d %B %Y")

    return "Requires Review (Ambiguous Deadline)"


# =========================================================
# STEP 4: REPORT GENERATOR & END-TO-END WORKFLOW (Component 7)
# =========================================================
def generate_markdown_report(consolidated: dict) -> str:
    lines = [
        "# Consolidated Meeting Intelligence Report",
        f"**Reference Date:** {consolidated['reference_date']}",
        f"**Total Meetings Processed:** {len(consolidated['meetings'])}",
        "",
        "---",
    ]
    for idx, m in enumerate(consolidated["meetings"], 1):
        s, intel = m["summary"], m["intelligence"]
        lines.append(f"\n## {idx}. {s['meeting_name']} (`{m['source_file']}`)")
        lines.append(f"**Participants:** {', '.join(s['participants'])}")
        lines.append(f"**Main Topics:** {', '.join(s['main_topics'])}")
        lines.append(f"\n### Summary\n{s['summary']}\n")
        lines.append("**Key Discussion Points:**")
        for pt in s["key_discussion_points"]:
            lines.append(f"- {pt}")

        lines.append("\n### Action Items")
        if not m["action_items"]:
            lines.append("_No action items identified._")
        for a in m["action_items"]:
            lines.append(
                f"- **{a['task_description']}** | Owner: {a['employee_full_name']} ({a['employee_role']}, {a['employee_email']}) "
                f"| Deadline: {a['resolved_deadline']} (Original: {a['original_deadline']}) "
                f"| Priority: {a['priority']} | Urgency: {a['urgency']} | Status: {a['assignment_status']} "
                f"| Evidence ({a['timestamp']}): \"{a['supporting_evidence']}\""
            )

        for key in ["decisions", "risks", "dependencies", "open_questions"]:
            lines.append(f"\n### {key.replace('_', ' ').title()}")
            if not intel[key]:
                lines.append(f"_No {key.replace('_', ' ')} recorded._")
            for item in intel[key]:
                lines.append(
                    f"- **{item['description']}** ({item.get('timestamp', 'N/A')}): \"{item['supporting_evidence']}\""
                )
        lines.append("\n---")
    return "\n".join(lines)


def run_workflow(transcripts: dict, people_raw, ref_date: date, model_name: str) -> dict:
    llm = init_chat_model(model=model_name, model_provider="groq", temperature=0)
    summary_chain, action_chain, classify_chain, intel_chain = build_chains(llm)
    directory = normalize_people_directory(people_raw)

    meetings_output = []
    for filename, text in transcripts.items():
        # Run Chain 1, Chain 2, and Chain 4
        summary = summary_chain.invoke({"filename": filename, "transcript": text})
        raw_actions = action_chain.invoke({"transcript": text}).items
        intel = intel_chain.invoke({"transcript": text})

        enriched_actions = []
        for item in raw_actions:
            emp = lookup_employee(item.owner_name, directory)
            resolved_date = resolve_deadline(item.original_deadline, ref_date)

            # Run Chain 3 for each action item
            cls = classify_chain.invoke({
                "summary": summary.summary,
                "task": item.task_description,
                "status": item.assignment_status,
                "original_deadline": item.original_deadline or "Unspecified",
                "resolved_deadline": resolved_date,
            })

            enriched_actions.append({
                "meeting_name": summary.meeting_name,
                "task_description": item.task_description,
                "employee_full_name": emp["full_name"],
                "employee_email": emp["email"],
                "employee_role": emp["role"],
                "original_deadline": item.original_deadline or "Unspecified",
                "resolved_deadline": resolved_date,
                "priority": cls.priority,
                "urgency": cls.urgency,
                "rationale": cls.rationale,
                "assignment_status": item.assignment_status,
                "timestamp": item.timestamp,
                "supporting_evidence": item.supporting_evidence,
            })

        meetings_output.append({
            "source_file": filename,
            "summary": summary.model_dump(),
            "action_items": enriched_actions,
            "intelligence": intel.model_dump(),
        })

    consolidated = {
        "reference_date": ref_date.strftime("%d %B %Y"),
        "meetings": meetings_output,
    }
    consolidated["markdown_report"] = generate_markdown_report(consolidated)
    return consolidated


# =========================================================
# STEP 5: STREAMLIT APPLICATION (3 Sections)
# =========================================================
st.set_page_config(page_title="AI-Powered Meeting Intelligence System", layout="wide")
st.title("AI-Powered Meeting Intelligence System")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Groq API Key", value=os.getenv("GROQ_API_KEY", ""), type="password")
    if api_key:
        os.environ["GROQ_API_KEY"] = api_key
    model_name = st.selectbox("Groq Model", ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"])

# --- Section 1: Input ---
st.header("1. Input")
c1, c2, c3 = st.columns(3)
txts = c1.file_uploader("Upload Meeting Transcripts (.txt)", type=["txt"], accept_multiple_files=True)
ppl = c2.file_uploader("Upload Employee Directory (people.json)", type=["json"])
ref = c3.date_input("Select Reference Date", value=date(2026, 12, 10))

if st.button("Process Meetings", type="primary"):
    if not os.getenv("GROQ_API_KEY"):
        st.error("Please enter your Groq API Key in the sidebar or .env file.")
    elif not txts or not ppl:
        st.error("Please upload both the meeting transcript files (.txt) and people.json.")
    else:
        with st.spinner("Processing all meetings through LangChain chains..."):
            st.session_state["results"] = run_workflow(
                {f.name: f.read().decode("utf-8") for f in txts},
                json.load(ppl),
                ref,
                model_name,
            )
        st.success("All meetings processed successfully!")

# --- Section 2: Results ---
if "results" in st.session_state:
    res = st.session_state["results"]
    st.header("2. Results")
    t1, t2, t3 = st.tabs(["Meeting Summary", "Action Items", "Decisions & Risks"])

    with t1:
        for m in res["meetings"]:
            s = m["summary"]
            with st.expander(f"{s['meeting_name']} ({m['source_file']})", expanded=True):
                st.write(f"**Participants:** {', '.join(s['participants'])}")
                st.write(f"**Main Topics:** {', '.join(s['main_topics'])}")
                st.write(f"**Summary:** {s['summary']}")
                st.markdown("**Key Discussion Points:**")
                for pt in s["key_discussion_points"]:
                    st.markdown(f"- {pt}")

    with t2:
        rows = [a for m in res["meetings"] for a in m["action_items"]]
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("No action items found.")

    with t3:
        for m in res["meetings"]:
            intel = m["intelligence"]
            with st.expander(f"{m['summary']['meeting_name']} ({m['source_file']})", expanded=True):
                for sec in ["decisions", "risks", "dependencies", "open_questions"]:
                    st.subheader(sec.replace("_", " ").title())
                    if not intel[sec]:
                        st.caption(f"No {sec.replace('_', ' ')} identified.")
                    for item in intel[sec]:
                        st.markdown(
                            f"- **{item['description']}** (`{item.get('timestamp', 'N/A')}`): _{item['supporting_evidence']}_"
                        )

    # --- Section 3: Download Results ---
    st.header("3. Download Results")
    json_export = {k: v for k, v in res.items() if k != "markdown_report"}
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download Consolidated JSON",
        json.dumps(json_export, indent=2),
        "consolidated_report.json",
        "application/json",
    )
    d2.download_button(
        "Download Human-Readable Report (.md)",
        res["markdown_report"],
        "consolidated_report.md",
        "text/markdown",
    )