import streamlit as st
import re
from sklearn.metrics.pairwise import cosine_similarity

from src.job.helper import (
    extract_text_from_pdf,
    generate_candidate_embedding,
    fetch_linkedin_jobs,
    fetch_naukri_jobs,
    generate_all_job_embeddings,
    generate_job_embedding,
    rank_jobs,
    generate_skill_gap_and_roadmap,
)

st.set_page_config(page_title="JobSync", page_icon="🎯", layout="wide")
st.title("JobSync")
st.caption("Resume-based job matching, skill-gap analysis and personalized learning roadmap.")

DEFAULTS = {
    "candidate_profile": None, "candidate_embedding": None, "resume_name": None,
    "ranked_jobs": [], "analysis_result": None, "analysis_job_key": None,
    "manual_job": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def clean_text(value):
    value = re.sub(r"<[^>]+>", " ", str(value or ""))
    value = value.replace("&nbsp;", " ").replace("&amp;", "&")
    return re.sub(r"\s+", " ", value).strip()


def job_description(job, source):
    key = "descriptionText" if source == "LinkedIn" else "jobDescription"
    return clean_text(job.get(key, ""))


def label_job(item):
    job = item["job"]
    return (
        f"{job.get('title', 'Untitled role')} — "
        f"{job.get('companyName', 'Company not listed')} "
        f"({item.get('source', 'Source')}) | "
        f"{item.get('similarity_score', 0):.1%}"
    )


def show_analysis(result):
    gap = result.get("skill_gap_analysis", {})
    st.subheader("Skill-gap analysis")
    left, right = st.columns(2)
    with left:
        st.markdown("**Existing skills**")
        for skill in gap.get("existing_skills", []) or ["No skills returned."]:
            st.markdown(f"- {skill}")
    with right:
        st.markdown("**Missing skills**")
        for skill in gap.get("missing_skills", []) or ["No missing skills returned."]:
            st.markdown(f"- {skill}")
    st.markdown("**High-priority skills**")
    priorities = gap.get("high_priority_skills", [])
    st.write(", ".join(map(str, priorities)) if priorities else "Not specified.")
    if gap.get("summary"):
        st.info(gap["summary"])

    st.subheader("Personalized learning roadmap")
    roadmap = result.get("learning_roadmap", [])
    if not roadmap:
        st.warning("No roadmap steps were returned.")
    for number, step in enumerate(roadmap, 1):
        with st.expander(f"{number}. {step.get('skill', 'Learning step')} — {step.get('priority', 'Priority not specified')}"):
            st.write("**Reason:**", step.get("reason", "Not specified"))
            st.write("**Learning objectives**")
            for value in step.get("learning_objectives", []):
                st.markdown(f"- {value}")
            st.write("**Practical exercises**")
            for value in step.get("practical_exercises", []):
                st.markdown(f"- {value}")
            st.write("**Estimated duration:**", step.get("estimated_duration", "Not specified"))


# Resume upload and candidate profile
with st.sidebar:
    st.header("1. Resume upload")
    resume_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
    if st.button("Process resume", type="primary", use_container_width=True):
        if resume_file is None:
            st.error("Upload a PDF first.")
        else:
            try:
                with st.spinner("Extracting resume and building candidate profile..."):
                    resume_file.seek(0)
                    text = extract_text_from_pdf(resume_file)
                    if not text.strip():
                        raise ValueError("No readable text was extracted from the PDF.")
                    profile, embedding = generate_candidate_embedding(text)
                    st.session_state.candidate_profile = profile
                    st.session_state.candidate_embedding = embedding
                    st.session_state.resume_name = resume_file.name
                    st.session_state.ranked_jobs = []
                    st.session_state.analysis_result = None
                    st.session_state.manual_job = None
                st.success("Resume processed.")
            except Exception as exc:
                st.error(f"Resume processing failed: {exc}")

    if st.session_state.candidate_profile:
        st.success(f"Ready: {st.session_state.resume_name}")
        with st.expander("View extracted profile"):
            st.json(st.session_state.candidate_profile)

st.divider()
if st.session_state.candidate_profile is None:
    st.info("Upload and process your resume using the sidebar to start.")
    st.stop()

st.header("2. Choose job input method")
mode = st.radio("Job input", ["Search live jobs", "Paste a job description"], horizontal=True)

if mode == "Search live jobs":
    st.subheader("Job preferences")
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        title = st.text_input("Job title / keywords")
    with c2:
        location = st.text_input("Location", "India")
    with c3:
        rows = st.selectbox("Jobs per source", [10, 20, 30, 50], index=1)

    if st.button("Find and rank jobs", type="primary"):
        if not title.strip() or not location.strip():
            st.warning("Enter a job title and location.")
        else:
            try:
                with st.spinner("Fetching jobs and calculating semantic similarity..."):
                    linkedin = fetch_linkedin_jobs(title.strip(), location.strip(), int(rows))
                    naukri = fetch_naukri_jobs(title.strip(), location.strip(), int(rows))
                    embeddings = generate_all_job_embeddings(linkedin, naukri)
                    if not embeddings:
                        raise ValueError("No usable job descriptions were found.")
                    st.session_state.ranked_jobs = rank_jobs(
                        st.session_state.candidate_embedding,
                        embeddings,
                        top_n=len(embeddings),
                    )
                    st.session_state.analysis_result = None
                    st.session_state.analysis_job_key = None
                    st.session_state.manual_job = None
                st.success(
                    f"Ranked {len(st.session_state.ranked_jobs)} jobs "
                    f"({len(linkedin)} LinkedIn, {len(naukri)} Naukri)."
                )
            except Exception as exc:
                st.error(f"Job search/ranking failed: {exc}")

    ranked = st.session_state.ranked_jobs
    if ranked:
        st.header("3. Recommended jobs")
        st.caption(
            "Select a job card to view its skill-gap analysis and personalized roadmap. "
            "Similarity is a semantic match score, not a hiring probability."
        )

        for index, item in enumerate(ranked):
            job = item["job"]
            description = job_description(job, item["source"])
            apply_url = job.get("applyUrl") or job.get("jdURL") or job.get("link")
            is_selected = st.session_state.analysis_job_key == f"live-{index}"

            with st.container(border=True):
                card_col, score_col = st.columns([5, 1])
                with card_col:
                    st.subheader(job.get("title", "Untitled role"))
                    st.write(
                        f"**{job.get('companyName', 'Company not listed')}**"
                        f"  ·  {job.get('location', 'Location not listed')}"
                    )
                    st.caption(f"Source: {item.get('source', 'Not specified')}")
                with score_col:
                    st.metric("Match score", f"{item['similarity_score']:.1%}")

                action_col, link_col = st.columns([2, 5])
                with action_col:
                    clicked = st.button(
                        "View skill gap & roadmap" if not is_selected else "Refresh analysis",
                        key=f"view_job_{index}",
                        type="primary" if is_selected else "secondary",
                        use_container_width=True,
                    )
                with link_col:
                    if apply_url:
                        st.link_button("Open job posting", apply_url)

                with st.expander("View job description"):
                    st.write(description or "No description available.")

            if clicked:
                if not description:
                    st.error("This posting has no readable description. Choose another job.")
                else:
                    try:
                        with st.spinner("Generating skill-gap analysis and roadmap with Gemini..."):
                            result = generate_skill_gap_and_roadmap(
                                st.session_state.candidate_profile, [item]
                            )
                        st.session_state.analysis_result = result
                        st.session_state.analysis_job_key = f"live-{index}"
                        st.rerun()
                    except Exception as exc:
                        st.error(
                            "Job matching is complete, but Gemini analysis failed: "
                            f"{exc}"
                        )

            if is_selected and st.session_state.analysis_result:
                show_analysis(st.session_state.analysis_result)

else:
    st.subheader("Paste a specific job description")
    manual_title = st.text_input("Job title", placeholder="e.g. Junior Data Analyst")
    manual_company = st.text_input("Company (optional)")
    manual_location = st.text_input("Location (optional)")
    manual_description = st.text_area(
        "Job description", height=260,
        placeholder="Paste responsibilities, required skills and qualifications..."
    )
    if st.button("Match and analyze pasted job", type="primary"):
        if not manual_title.strip():
            st.warning("Enter the job title.")
        elif len(manual_description.strip()) < 80:
            st.warning("Paste a fuller job description (at least 80 characters).")
        else:
            try:
                with st.spinner("Comparing the job with your resume and generating analysis..."):
                    job_vector = generate_job_embedding(manual_description.strip())
                    score = float(cosine_similarity(
                        [st.session_state.candidate_embedding], [job_vector]
                    )[0][0])
                    manual_item = {
                        "job": {
                            "title": manual_title.strip(),
                            "companyName": manual_company.strip() or "Not provided",
                            "location": manual_location.strip() or "Not provided",
                            "descriptionText": manual_description.strip(),
                        },
                        "embedding": job_vector,
                        "source": "LinkedIn",
                        "similarity_score": score,
                    }
                    result = generate_skill_gap_and_roadmap(
                        st.session_state.candidate_profile,
                        [{
                            "job": manual_item["job"],
                            "source": "LinkedIn",
                            "similarity_score": score,
                        }]
                    )
                    st.session_state.manual_job = manual_item
                    st.session_state.analysis_result = result
                    st.session_state.analysis_job_key = "manual"
                st.success("Job matched and analyzed.")
            except Exception as exc:
                st.error(f"Manual job analysis failed: {exc}")

    if st.session_state.manual_job:
        st.metric("Semantic similarity", f"{st.session_state.manual_job['similarity_score']:.1%}")
        st.caption("Similarity is a semantic match score, not a hiring probability.")
        if st.session_state.analysis_result and st.session_state.analysis_job_key == "manual":
            show_analysis(st.session_state.analysis_result)

st.divider()
st.caption(
    "Semantic matching uses the same pretrained Sentence Transformer model for "
    "candidate and job text, followed by cosine similarity. Gemini generates the "
    "candidate profile, skill-gap analysis and learning roadmap."
)
