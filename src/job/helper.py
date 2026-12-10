import fitz
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from apify_client import ApifyClient
from sentence_transformers import SentenceTransformer
from urllib.parse import quote_plus
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

import streamlit as st

def get_secret(key):
    value = os.getenv(key)

    if value:
        return value

    try:
        return st.secrets[key]
    except Exception:
        return None


OPENAI_API_KEY = get_secret("OPENAI_API_KEY")
APIFY_API_KEY = get_secret("APIFY_API_KEY")

if not OPENAI_API_KEY or not APIFY_API_KEY:
    raise ValueError("Gemini or Apify API key is missing.")

model = SentenceTransformer("all-MiniLM-L6-v2")

client = genai.Client(api_key=OPENAI_API_KEY)

apify_client = ApifyClient(APIFY_API_KEY)

def extract_text_from_pdf(uploaded_file):
    """
    Extracts text from a PDF file.

    Args:
        uploaded_file: The uploaded PDF file.

    Returns:
        str: The extracted text from the PDF file.
    """
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    
    for page in doc:
        text += page.get_text()
    return text



def ask_openai(prompt, max_tokens=1000):

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            max_output_tokens=max_tokens
        )
    )

    return response.text
    
def extract_candidate_profile(resume_text):
    """
        Extracts candidate profile information from the given resume text.
    
        Args:
            resume_text (str): The text extracted from the candidate's resume."""

    prompt = f"""
    Analyze the following resume and extract the candidate's
    information into these four categories:

    1. Skills
    2. Projects
    3. Experience
    4. Education

    Instructions:
    - Extract only information explicitly mentioned in the resume.
    - Do not invent or assume any skills or experience.
    - Preserve important technical details of projects.
    - If any information is unavailable, return an empty list.
    - Return the output in valid JSON format.

    Resume:
    {resume_text}
    """

    response = ask_openai(prompt)

    candidate_profile = json.loads(response)

    return candidate_profile

    
#Fetch jobs from linkedin using the search query and location
def fetch_linkedin_jobs(search_query, location="India", rows=20):

    # Create LinkedIn search URL dynamically
    search_url = (
        "https://www.linkedin.com/jobs/search/"
        f"?keywords={quote_plus(search_query)}"
        f"&location={quote_plus(location)}"
    )

    # Prepare Apify actor input
    run_input = {
        "urls": [search_url],
        "datePosted": "anyTime",
        "companyIds": [],
        "under10Applicants": False,
        "autoConvertToAiSearch": True,
        "scrapeCompany": False,
        "limitPerSource": rows,
        "splitByLocation": False
    }

    # Execute Apify actor
    run = apify_client.actor("hKByXkMQaC5Qt9UMN").call(
        run_input=run_input
    )

    # Retrieve scraped job records
    jobs = list(
        apify_client.dataset(run.default_dataset_id).iterate_items()
    )

    return jobs

#Fetch jobs from naukri using the search query and location
def fetch_naukri_jobs(search_query, location="india", rows=20):

    run_input = {
        "jobBoard": "naukri",
        "keyword": search_query,
        "maxJobs": max(rows,50),
        "fetchDetails": False,
        "sortBy": "relevance",
        "experience": "all",
        "freshness": "all",
        "walkin": False,
        "language": "english"
    }

    run = apify_client.actor("alpcnRV9YI9lYVPWk").call(
        run_input=run_input
    )

    jobs = list(
        apify_client.dataset(run.default_dataset_id).iterate_items()
    )

    return jobs
def generate_embedding(text):
    """
    Generates an embedding for the given text using the SentenceTransformer model.

    Args:
        text (str): The input text to generate an embedding for.
    """
    embedding = model.encode(text)
    return embedding
def generate_candidate_embedding(resume_text):
    candidate_profile = extract_candidate_profile(resume_text)

    candidate_text = json.dumps(candidate_profile, ensure_ascii=False)

    candidate_embedding = generate_embedding(candidate_text)

    return candidate_profile, candidate_embedding

def generate_job_embedding(job_description):
    """
    Generates an embedding for a job description.
    """
    job_embedding = generate_embedding(job_description)

    return job_embedding 
def generate_all_job_embeddings(linkedin_jobs, naukri_jobs):

    job_embeddings = []

    # LinkedIn jobs
    for job in linkedin_jobs:
        description = job.get("descriptionText", "")

        if description.strip():
            embedding = generate_job_embedding(description)

            job_embeddings.append({
                "job": job,
                "embedding": embedding,
                "source": "LinkedIn"
            })

    # Naukri jobs
    for job in naukri_jobs:
        description = job.get("jobDescription", "")

        if description.strip():
            embedding = generate_job_embedding(description)

            job_embeddings.append({
                "job": job,
                "embedding": embedding,
                "source": "Naukri"
            })

    return job_embeddings
def rank_jobs(candidate_embedding, job_embeddings, top_n=10):
    """
    Ranks jobs according to their cosine similarity with the candidate.
    """

    ranked_jobs = []

    for item in job_embeddings:

        job_embedding = item["embedding"]

        similarity_score = cosine_similarity(
            [candidate_embedding],
            [job_embedding]
        )[0][0]

        ranked_jobs.append({
            "job": item["job"],
            "source": item["source"],
            "similarity_score": float(similarity_score)
        })

    ranked_jobs.sort(
        key=lambda x: x["similarity_score"],
        reverse=True
    )

    return ranked_jobs[:top_n]
import json


def generate_skill_gap_and_roadmap(candidate_profile, recommended_jobs):
    """
    Generates skill-gap analysis and a personalized learning roadmap
    using Gemini.
    """

    # Extract job descriptions from recommended jobs
    job_descriptions = []

    for item in recommended_jobs:
        if len(job_descriptions) >= 5:
         break

        job = item["job"]

        if item["source"] == "LinkedIn":
            description = job.get("descriptionText", "")

        elif item["source"] == "Naukri":
            description = job.get("jobDescription", "")

        else:
            continue

        if description.strip():
            job_descriptions.append({
                "title": job.get("title", "Not available"),
                "company": job.get("companyName", "Not available"),
                "source": item["source"],
                "similarity_score": item["similarity_score"],
                "description": description[:4000]
            })

    prompt = f"""
    You are a career guidance and skill-gap analysis assistant.

    Analyze the candidate profile and recommended job descriptions.

    CANDIDATE PROFILE:
    {json.dumps(candidate_profile, ensure_ascii=False)}

    RECOMMENDED JOBS:
    {json.dumps(job_descriptions, ensure_ascii=False)}

    Perform the following tasks:

    1. SKILL GAP ANALYSIS
    - Identify skills the candidate already possesses.
    - Identify skills required by recommended jobs but not demonstrated
      in the candidate profile.
    - Identify skills that appear frequently across the recommended jobs.
    - Distinguish essential requirements from preferred requirements.
    - Do not assume that the candidate possesses a skill unless it
      is explicitly supported by the profile.
    - Do not classify unrelated words as skills.

    2. PERSONALIZED LEARNING ROADMAP
    - Create a learning roadmap based on the identified skill gaps.
    - Prioritize skills according to their relevance across the
      recommended jobs.
    - Explain what the candidate should learn and why.
    - Suggest practical projects or exercises where relevant.
    - Define a logical learning sequence.
    - Estimate learning time realistically based on the complexity
      of each skill.
    - Avoid recommending skills that are not supported by the
      recommended job descriptions.

    IMPORTANT:
    - Base your analysis only on the supplied information.
    - Do not invent candidate qualifications or job requirements.
    - If information is insufficient, explicitly mention it.
    - Do not force a fixed number of skills or roadmap stages.

    Return ONLY valid JSON in the following structure:

    {{
        "skill_gap_analysis": {{
            "existing_skills": [],
            "missing_skills": [],
            "high_priority_skills": [],
            "summary": ""
        }},
        "learning_roadmap": [
            {{
                "skill": "",
                "reason": "",
                "learning_objectives": [],
                "practical_exercises": [],
                "estimated_duration": "",
                "priority": ""
            }}
        ]
    }}
    """

    response = ask_openai(prompt, max_tokens=4000)

    try:
        result = json.loads(response)
    except json.JSONDecodeError:
        raise ValueError(
            "Gemini did not return valid JSON. Please retry."
        )

    return result