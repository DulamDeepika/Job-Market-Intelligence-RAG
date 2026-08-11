from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM


# ==========================================
# 1. LOAD EMBEDDING MODEL
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 2. LOAD CHROMADB
# ==========================================

vectorstore = Chroma(
    persist_directory="embeddings/job_market_db",
    embedding_function=embeddings
)


# ==========================================
# 3. CONNECT TO OLLAMA
# ==========================================

llm = OllamaLLM(
    model="llama3.2"
)

print("RAG system loaded successfully!")


# ==========================================
# 4. GET USER QUESTION
# ==========================================

query = input("\nAsk your job market question: ")


# ==========================================
# 5. GET USER SKILLS
# ==========================================

user_skills = input(
    "\nEnter your skills separated by commas: "
)

user_skill_list = [
    skill.strip().lower()
    for skill in user_skills.split(",")
]


# ==========================================
# 6. RETRIEVE RELEVANT JOBS
# ==========================================

results = vectorstore.similarity_search(
    query,
    k=3
)


# ==========================================
# 7. EXTRACT REQUIRED SKILLS FOR EACH JOB
# ==========================================

job_match_data = []

for doc in results:

    required_skills_for_job = set()

    for line in doc.page_content.splitlines():

        if line.startswith("Skills:"):

            skills_text = line.replace(
                "Skills:",
                ""
            ).strip()

            for skill in skills_text.split(","):

                required_skills_for_job.add(
                    skill.strip().lower()
                )

    # Calculate matching skills
    matching_for_job = (
        required_skills_for_job.intersection(
            set(user_skill_list)
        )
    )

    # Calculate match percentage
    if len(required_skills_for_job) > 0:

        match_percentage = (
            len(matching_for_job)
            / len(required_skills_for_job)
        ) * 100

    else:

        match_percentage = 0

    job_match_data.append({
        "document": doc,
        "required_skills": required_skills_for_job,
        "matching_skills": matching_for_job,
        "match_percentage": match_percentage
    })


# ==========================================
# 8. SORT JOBS BY MATCH SCORE
# ==========================================

job_match_data.sort(
    key=lambda x: x["match_percentage"],
    reverse=True
)


# ==========================================
# 9. DISPLAY RELEVANT JOBS
# ==========================================

print("\nRelevant job information:\n")

for i, job in enumerate(job_match_data, start=1):

    doc = job["document"]

    print(f"--- Job {i} ---")

    print(doc.page_content)

    print()


# ==========================================
# 10. OVERALL SKILL GAP ANALYSIS
# ==========================================

required_skills = set()

for job in job_match_data:

    required_skills.update(
        job["required_skills"]
    )


user_skill_set = set(user_skill_list)

matching_skills = (
    required_skills.intersection(
        user_skill_set
    )
)

missing_skills = (
    required_skills.difference(
        user_skill_set
    )
)


# ==========================================
# 11. DISPLAY SKILL GAP
# ==========================================

print("\n===== SKILL GAP ANALYSIS =====")

print("\nYour Skills:")

for skill in user_skill_list:

    if skill in required_skills:

        print(f"✅ {skill.title()}")

    else:

        print(f"ℹ️ {skill.title()}")


print("\nMatching Required Skills:")

for skill in sorted(matching_skills):

    print(f"✅ {skill.title()}")


print("\nMissing Skills:")

for skill in sorted(missing_skills):

    print(f"❌ {skill.title()}")


# ==========================================
# 12. JOB RECOMMENDATIONS WITH MATCH SCORE
# ==========================================

print("\n===== JOB RECOMMENDATIONS =====")

for i, job in enumerate(job_match_data, start=1):

    doc = job["document"]

    score = job["match_percentage"]

    print(
        f"{i}. {doc.metadata['job_title']} "
        f"— {score:.0f}% Match"
    )

    print(
        f"   Company: "
        f"{doc.metadata['company']}"
    )

    print(
        f"   Location: "
        f"{doc.metadata['location']}"
    )

    print()


# ==========================================
# 13. CREATE RAG CONTEXT
# ==========================================

context = "\n\n".join(
    [
        job["document"].page_content
        for job in job_match_data
    ]
)


# ==========================================
# 14. CREATE AI PROMPT
# ==========================================

prompt = f"""

You are a Job Market Intelligence Assistant.

Use ONLY the provided job information and the
calculated skill analysis.

JOB INFORMATION:

{context}


USER SKILLS:

{user_skills}


CALCULATED MATCHING SKILLS:

{", ".join(sorted(matching_skills))}


CALCULATED MISSING SKILLS:

{", ".join(sorted(missing_skills))}


USER QUESTION:

{query}


Give a clear and concise response.

Explain:

1. Important skills required
2. Skills the user already has
3. Skills the user is missing
4. The most relevant recommended jobs
5. A short recommendation for improving the user's skills

IMPORTANT:

Do NOT recalculate or contradict the provided
matching skills or missing skills.

Use the calculated skill analysis exactly.
"""


# ==========================================
# 15. GENERATE AI ANSWER
# ==========================================

response = llm.invoke(prompt)


# ==========================================
# 16. DISPLAY AI ANSWER
# ==========================================

print("\n===== AI ANSWER =====")

print(response)