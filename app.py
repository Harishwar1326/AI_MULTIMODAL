try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional during setup
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()

import streamlit as st

from src.document_analyzer.analyzer import analyze_uploaded_document


st.set_page_config(
    page_title="Multimodal Document Analyzer",
    page_icon="📄",
    layout="wide",
)


st.markdown(
    """
    <style>
    .main {
        padding-top: 1.5rem;
    }
    .section-card {
        border: 1px solid rgba(49, 51, 63, 0.15);
        border-radius: 0.85rem;
        padding: 1rem 1.1rem;
        margin-bottom: 0.9rem;
        background: white;
    }
    .muted {
        color: #5f6b7a;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Multimodal Document Analyzer")
st.caption(
    "Upload a PDF, scanned PDF, or image and get a structured, beginner-friendly document analysis."
)

uploaded_file = st.file_uploader(
    "Upload document",
    type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"],
    accept_multiple_files=False,
)

if uploaded_file is None:
    st.info("Upload a document to extract text, detect tables, inspect visuals, and organize sections.")
    st.stop()

analysis = analyze_uploaded_document(uploaded_file)

if analysis.error:
    st.error(analysis.error)
    st.stop()

left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("Document Summary")
    st.write(analysis.summary or "No summary could be generated from the uploaded content.")

    st.subheader("Smart Section Navigator")
    if analysis.sections:
        section_titles = [section.title for section in analysis.sections]
        selected_title = st.radio("Jump to section", section_titles, index=0)
        selected_section = next(
            section for section in analysis.sections if section.title == selected_title
        )
        st.markdown(f'<div class="section-card">', unsafe_allow_html=True)
        st.markdown(f"**{selected_section.title}**")
        st.write(selected_section.content or "No content extracted for this section.")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.write("No logical sections were detected in this document.")

with right_col:
    st.subheader("Structured Output")
    st.write(f"**File:** {analysis.file_name}")
    st.write(f"**Type:** {analysis.document_type}")
    st.write(f"**Pages:** {analysis.page_count}")

    text_tab, table_tab, visual_tab, form_tab, knowledge_tab, concept_tab, socratic_tab, radar_tab = st.tabs(
        ["Extracted Text", "Tables", "Visual Analysis", "Form Fields", "Knowledge Diagnostic", "Concept Web", "Socratic Companion", "Prerequisite Radar"]
    )

    with text_tab:
        st.text_area(
            "Extracted text",
            value=analysis.extracted_text or "No text could be extracted.",
            height=320,
        )

    with table_tab:
        if analysis.tables:
            for index, table in enumerate(analysis.tables, start=1):
                st.markdown(f"#### Table {index}")
                st.dataframe(table, use_container_width=True)
        else:
            st.write("No tables were detected.")

    with visual_tab:
        if analysis.visual_descriptions:
            for description in analysis.visual_descriptions:
                st.markdown(f"- {description}")
        else:
            st.write("No visual elements were detected or OCR text was unavailable.")

    with form_tab:
        if analysis.form_fields:
            st.dataframe(analysis.form_fields, use_container_width=True)
        else:
            st.write("No form-like fields were detected.")

    with knowledge_tab:
        st.markdown("**Socratic Knowledge Probe**")
        if not analysis.knowledge_questions:
            st.write("No knowledge questions could be generated for this document.")
        else:
            answers = []
            for i, q in enumerate(analysis.knowledge_questions):
                st.markdown(f"**Q{i+1}. {q['question']}**")
                ans = st.text_area(f"Your answer {i+1}", key=f"answer_{i}", height=120)
                answers.append(ans)

            if st.button("Evaluate my answers"):
                try:
                    from src.document_analyzer.knowledge import evaluate_answers

                    results = evaluate_answers(answers, analysis.knowledge_questions, analysis.extracted_text)
                except Exception as e:
                    st.error(f"Failed to evaluate answers: {e}")
                    results = []

                rows = []
                for idx, res in enumerate(results):
                    rows.append({
                        "question": analysis.knowledge_questions[idx]["question"],
                        "status": res.get("status", "gap"),
                        "score": round(res.get("score", 0.0), 2),
                        "matched_snippets": " ".join(res.get("matched", [])[:3]),
                    })
                st.dataframe(rows)

    with socratic_tab:
        st.markdown("**Socratic Study Companion**")
        if not analysis.layered_questions:
            st.write("No Socratic questions could be generated for this document.")
        else:
            # group by layer
            layers = {"recall": [], "comprehension": [], "analysis": []}
            for q in analysis.layered_questions:
                layers.setdefault(q["layer"], []).append(q)

            engagement = {s.title: False for s in analysis.sections}

            for layer_name in ["recall", "comprehension", "analysis"]:
                st.markdown(f"**{layer_name.title()} Questions**")
                for q in layers.get(layer_name, [])[:8]:
                    st.markdown(f"**{q['id']}. {q['question']}**")
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        ans = st.text_area(f"Answer {q['id']}", key=f"s_ans_{q['id']}", height=100)
                    with col2:
                        if st.button(f"Reveal hint {q['id']}", key=f"hint_{q['id']}"):
                            st.info(q.get("hint", "No hint available."))
                        if st.button(f"Reveal answer {q['id']}", key=f"ans_{q['id']}"):
                            st.success(q.get("model_answer", "No model answer available."))
                    # mark engagement when student typed an answer or revealed answer
                    if ans and ans.strip():
                        # find section mentions
                        for s in analysis.sections:
                            if (q.get("model_answer") or "").strip() and (q.get("model_answer")[:30].lower() in s.content.lower()):
                                engagement[s.title] = True

            # compute readiness score: simple heuristic (percent of questions answered)
            total_q = len(analysis.layered_questions)
            answered = sum(1 for q in analysis.layered_questions if st.session_state.get(f"s_ans_{q['id']}", "").strip())
            readiness = int((answered / total_q) * 100) if total_q else 0
            st.markdown(f"**Readiness Score:** {readiness} / 100")

            # Topic Mastery Map
            st.markdown("**Topic Mastery Map**")
            mastery_rows = []
            for s in analysis.sections:
                mastery_rows.append({"section": s.title, "engaged": engagement.get(s.title, False)})
            st.dataframe(mastery_rows)

    with radar_tab:
        st.markdown("**Knowledge Gap Radar (Prerequisites)**")
        if not analysis.prerequisite_gaps:
            st.write("No prerequisite concepts detected in this document.")
        else:
            for gap in analysis.prerequisite_gaps:
                st.markdown(f"- **{gap['concept']}** — {gap['difficulty']}")
                with st.expander("Details"):
                    st.write(gap.get("micro_explanation"))
                    st.write("**Why assumed:** " + gap.get("why", ""))
                    st.write("**Suggested search:** " + gap.get("suggested_query", ""))

    with concept_tab:
        st.markdown("**Concept Relationship Web**")
        if not analysis.concept_nodes:
            st.write("No concepts detected in this document.")
        else:
            concepts = [n["label"] for n in analysis.concept_nodes]
            selected = st.selectbox("Select a concept to inspect", concepts)
            st.markdown("**Top related concepts**")
            related = [e for e in analysis.concept_edges if e["source"] == selected or e["target"] == selected]
            related_sorted = sorted(related, key=lambda x: x["weight"], reverse=True)
            for r in related_sorted[:10]:
                st.write(f"{r['source']} — {r['target']} (co-occurs in {r['weight']} sections)")

            occurrences = [s for s in analysis.sections if selected.lower() in s.content.lower()]
            if occurrences:
                st.markdown("**Occurrences (sections)**")
                for occ in occurrences:
                    st.markdown(f"- **{occ.title}** (page {occ.page_number}): {occ.content[:200]}...")
            else:
                st.write("No section occurrences found for this concept. Try a different concept or refine the document input.")

# Raw structured JSON output removed per UX request to avoid exposing raw data
