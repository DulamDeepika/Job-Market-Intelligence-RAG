import streamlit as st

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Job Market Intelligence Assistant",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# LOAD RAG SYSTEM
# ==========================================

@st.cache_resource
def load_rag_system():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        persist_directory="embeddings/job_market_db",
        embedding_function=embeddings
    )

    llm = OllamaLLM(
        model="llama3.2"
    )

    return vectorstore, llm


vectorstore, llm = load_rag_system()


# ==========================================
# TITLE
# ==========================================

st.title("🤖 Job Market Intelligence Assistant")

st.write(
    "Analyze job requirements, identify skill gaps, "
    "and discover relevant job opportunities using "
    "RAG and Large Language Models."
)


# ==========================================
# USER INPUT
# ==========================================

st.subheader("🎯 Enter Your Skills")

user_skills = st.text_input(
    "Skills",
    placeholder="Example: Python, SQL, Excel"
)


st.subheader("💬 Ask Your Question")

query = st.text_area(
    "Job Market Question",
    placeholder="Example: What skills are required for Data Analyst jobs?"
)


# ==========================================
# BUTTONS
# ==========================================

col1, col2 = st.columns(2)

with col1:
    analyze_button = st.button(
        "🔍 Analyze Jobs",
        use_container_width=True
    )

with col2:
    reset_button = st.button(
        "🔄 New Analysis",
        use_container_width=True
    )


# ==========================================
# RESET
# ==========================================

if reset_button:

    st.rerun()


# ==========================================
# ANALYZE
# ==========================================

if analyze_button:

    if not user_skills or not query:

        st.warning(
            "Please enter both your skills and your question."
        )

    else:

        # ==========================================
        # USER SKILLS
        # ==========================================

        user_skill_list = [
            skill.strip().lower()
            for skill in user_skills.split(",")
            if skill.strip()
        ]

        user_skill_set = set(user_skill_list)


        # ==========================================
        # RAG RETRIEVAL
        # ==========================================

        with st.spinner(
            "🔎 Searching relevant jobs..."
        ):

            results = vectorstore.similarity_search(
                query,
                k=3
            )


        # ==========================================
        # JOB MATCHING
        # ==========================================

        job_match_data = []

        query_words = set(
            query.lower()
            .replace("?", "")
            .split()
        )


        for doc in results:

            required_skills_for_job = set()


            # Extract required skills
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


            # Skill matching
            matching_for_job = (
                required_skills_for_job.intersection(
                    user_skill_set
                )
            )


            if required_skills_for_job:

                skill_score = (
                    len(matching_for_job)
                    / len(required_skills_for_job)
                ) * 100

            else:

                skill_score = 0


            # ==========================================
            # TITLE RELEVANCE
            # ==========================================

            job_title = doc.metadata[
                "job_title"
            ].lower()

            title_words = set(
                job_title.split()
            )

            title_matches = (
                title_words.intersection(
                    query_words
                )
            )


            if title_words:

                title_score = (
                    len(title_matches)
                    / len(title_words)
                ) * 100

            else:

                title_score = 0


            # ==========================================
            # FINAL MATCH SCORE
            # ==========================================

            final_score = (
                skill_score * 0.70
                +
                title_score * 0.30
            )


            job_match_data.append({

                "document": doc,

                "required_skills":
                    required_skills_for_job,

                "matching_skills":
                    matching_for_job,

                "skill_score":
                    skill_score,

                "title_score":
                    title_score,

                "match_percentage":
                    final_score
            })


        # ==========================================
        # SORT JOBS
        # ==========================================

        job_match_data.sort(
            key=lambda x: x["match_percentage"],
            reverse=True
        )


        # ==========================================
        # OVERALL SKILLS
        # ==========================================

        required_skills = set()


        for job in job_match_data:

            required_skills.update(
                job["required_skills"]
            )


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
        # SKILL GAP ANALYSIS
        # ==========================================

        st.divider()

        st.header("📊 Skill Gap Analysis")

        col1, col2 = st.columns(2)


        with col1:

            st.subheader("Your Skills")

            for skill in user_skill_list:

                if skill in required_skills:

                    st.write(
                        f"✅ {skill.title()}"
                    )

                else:

                    st.write(
                        f"ℹ️ {skill.title()}"
                    )


        with col2:

            st.subheader("Missing Skills")

            if missing_skills:

                for skill in sorted(
                    missing_skills
                ):

                    st.write(
                        f"❌ {skill.title()}"
                    )

            else:

                st.success(
                    "🎉 You have all the required skills!"
                )


        # ==========================================
        # BEST JOB MATCH
        # ==========================================

        best_job = job_match_data[0]

        best_doc = best_job["document"]

        best_score = best_job[
            "match_percentage"
        ]


        st.divider()

        st.header("🏆 Best Job Match")

        st.success(
            f"**{best_doc.metadata['job_title']}** "
            f"at **{best_doc.metadata['company']}** "
            f"— {best_score:.0f}% Match"
        )

        st.write(
            f"📍 **Location:** "
            f"{best_doc.metadata['location']}"
        )

        st.write(
            f"🧠 **Skill Match:** "
            f"{best_job['skill_score']:.0f}%"
        )

        st.write(
            f"🎯 **Title Relevance:** "
            f"{best_job['title_score']:.0f}%"
        )


        # ==========================================
        # LEARNING RECOMMENDATIONS
        # ==========================================

        st.divider()

        st.header(
            "📚 Recommended Skills to Learn"
        )


        if missing_skills:

            learning_priority = [
                "power bi",
                "statistics",
                "reporting",
                "data validation"
            ]


            prioritized_skills = []


            for skill in learning_priority:

                if skill in missing_skills:

                    prioritized_skills.append(
                        skill
                    )


            for skill in sorted(
                missing_skills
            ):

                if skill not in prioritized_skills:

                    prioritized_skills.append(
                        skill
                    )


            for index, skill in enumerate(
                prioritized_skills,
                start=1
            ):

                st.subheader(
                    f"{index}. {skill.title()}"
                )


                if skill == "power bi":

                    st.write(
                        "📊 Learn dashboard creation, "
                        "data modeling, DAX, and "
                        "business reporting."
                    )

                elif skill == "statistics":

                    st.write(
                        "📈 Learn descriptive statistics, "
                        "probability, correlation, and "
                        "hypothesis testing."
                    )

                elif skill == "reporting":

                    st.write(
                        "📋 Practice creating business "
                        "reports and presenting "
                        "data-driven insights."
                    )

                elif skill == "data validation":

                    st.write(
                        "🔎 Learn data quality checks, "
                        "missing-value handling, "
                        "duplicate detection, and "
                        "validation rules."
                    )

                else:

                    st.write(
                        "📚 Build practical knowledge "
                        "through projects and exercises."
                    )


        else:

            st.success(
                "🎉 No skill gaps found!"
            )


        # ==========================================
        # JOB RECOMMENDATIONS
        # ==========================================

        st.divider()

        st.header("🎯 Job Recommendations")


        for index, job in enumerate(
            job_match_data,
            start=1
        ):

            doc = job["document"]

            score = job[
                "match_percentage"
            ]


            st.subheader(
                f"{index}. "
                f"{doc.metadata['job_title']}"
            )

            st.write(
                f"🏢 **Company:** "
                f"{doc.metadata['company']}"
            )

            st.write(
                f"📍 **Location:** "
                f"{doc.metadata['location']}"
            )

            st.write(
                f"🎯 **Match Score:** "
                f"{score:.0f}%"
            )

            st.write(
                f"🧠 **Skill Match:** "
                f"{job['skill_score']:.0f}%"
            )

            st.write(
                f"📌 **Title Relevance:** "
                f"{job['title_score']:.0f}%"
            )

            st.progress(
                min(
                    int(score),
                    100
                )
            )


        # ==========================================
        # RAG CONTEXT
        # ==========================================

        context = "\n\n".join(
            job["document"].page_content
            for job in job_match_data
        )


        # ==========================================
        # AI PROMPT
        # ==========================================

        prompt = f"""

You are a Job Market Intelligence Assistant.

Answer the user's question using ONLY the
provided job information.

USER QUESTION:

{query}


USER SKILLS:

{user_skills}


REQUIRED SKILLS:

{", ".join(
    sorted(required_skills)
)}


MATCHING SKILLS:

{", ".join(
    sorted(matching_skills)
)}


MISSING SKILLS:

{", ".join(
    sorted(missing_skills)
)}


BEST JOB:

{best_doc.metadata['job_title']}

Company:
{best_doc.metadata['company']}

Location:
{best_doc.metadata['location']}

Match Score:
{best_score:.0f}%


JOB INFORMATION:

{context}


Give a concise answer.

IMPORTANT:

Use the calculated matching skills exactly.

Use the calculated missing skills exactly.

Do not remove any missing skill.

Do not invent job information.

Use the calculated job match score.
"""


        # ==========================================
        # GENERATE AI ANSWER
        # ==========================================

        with st.spinner(
            "🤖 Llama 3.2 is generating your answer..."
        ):

            response = llm.invoke(
                prompt
            )


        # ==========================================
        # AI ANSWER
        # ==========================================

        st.divider()

        st.header(
            "🤖 AI Job Market Analysis"
        )

        st.write(response)