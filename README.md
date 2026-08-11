#  Job Market Intelligence Assistant

An AI-powered Job Market Intelligence application built using Retrieval-Augmented Generation (RAG), ChromaDB, Hugging Face Embeddings, Ollama, and Llama 3.2. The application analyzes job requirements, identifies skill gaps, ranks relevant job opportunities, and provides personalized learning recommendations.

##  Features

-  Semantic job search using RAG
-  ChromaDB vector database
-  Llama 3.2 AI analysis through Ollama
-  Skill gap analysis
-  Best job matching
-  Job recommendations with match scores
-  Recommended skills to learn
-  Interactive Streamlit web application

##  Technologies Used

Python, Streamlit, LangChain, ChromaDB, Hugging Face Embeddings, Sentence Transformers, Ollama, Llama 3.2, Pandas, and NumPy.

##  How It Works

The user enters their skills and asks a job-market question. The system converts the query into embeddings and searches the ChromaDB vector database to retrieve the most relevant job descriptions. The retrieved jobs are then analyzed to identify matching and missing skills. Jobs are ranked using skill matching and title relevance. Finally, Llama 3.2 generates an AI-powered job market analysis.

##  Job Matching Algorithm

The application calculates the final job match score using:

Skill Match = 70%

Title Relevance = 30%

Final Match Score = (Skill Match × 0.70) + (Title Relevance × 0.30)

This helps rank jobs based on both the user's skills and the relevance of the job to the user's question.

##  Skill Gap Analysis

The application compares the user's skills with the skills required by relevant jobs.

For example:

User Skills:
Python, SQL, Excel

Missing Skills:
Power BI, Statistics, Reporting, Data Validation

The system then recommends the missing skills that the user should learn.

##  Example

User Question:
"What skills are required for Data Analyst jobs?"

User Skills:
Python, SQL, Excel

Example Result:

 Best Job Match: Data Analyst at Tech Solutions

 Location: Hyderabad

 Match Score: 72%

Matching Skills:
Python, SQL, Excel

Missing Skills:
Power BI, Statistics, Reporting, Data Validation

##  Project Structure

Job-Market-Intelligence-RAG/
├── app.py
├── load_data.py
├── rag_chat.py
├── rag_setup.py
├── test_ollama.py
├── requirements.txt
└── data/
    └── job_descriptions.csv

##  Installation

Clone the repository:

git clone https://github.com/DulamDeepika/Job-Market-Intelligence-RAG.git

Open the project:

cd Job-Market-Intelligence-RAG

Create a virtual environment:

python -m venv venv

Activate the environment on Windows:

venv\Scripts\activate

Install the required packages:

pip install -r requirements.txt

##  Ollama Setup

Make sure Ollama is installed and the Llama 3.2 model is available.

Check the installed models:

ollama list

If required, download the model:

ollama pull llama3.2

##  Run the Application

Start the Streamlit application:

streamlit run app.py

Then open:

http://localhost:8501

##  Application Workflow

User Skills + Job Question
        ↓
Hugging Face Embeddings
        ↓
ChromaDB Vector Search
        ↓
Relevant Job Retrieval
        ↓
Skill Gap Analysis
        ↓
Job Match Scoring
        ↓
Best Job Recommendation
        ↓
Learning Recommendations
        ↓
Llama 3.2 AI Analysis

##  Future Enhancements

- Resume upload and automatic skill extraction
- Resume-to-job matching
- Real-time job-board integration
- Salary-based recommendations
- Experience-level matching
- Location-based filtering
- Job trend analysis
- Personalized learning roadmap
- Cloud deployment

## Author

Gnanadeepika

B.Tech — Computer Science / Artificial Intelligence

##  Project Highlights

This project demonstrates practical implementation of Retrieval-Augmented Generation (RAG), Generative AI, Large Language Models, Vector Databases, Semantic Search, Natural Language Processing, Recommendation Systems, Skill Gap Analysis, Python, and Streamlit.
