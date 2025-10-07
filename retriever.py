import os
import json
from typing import Optional

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv

import pandas as pd
from pandasai import SmartDataframe

# Load .env
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
pandasai_api_key = os.getenv("PANDASAI_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found")
if not pandasai_api_key:
    raise ValueError("PANDASAI_API_KEY not found")

# Embedding
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector store
vectordb = Chroma(
    persist_directory="esg_bot/rag/vector_store",
    collection_name="esg_collection",
    embedding_function=embedding_model,
)

retriever = vectordb.as_retriever(search_kwargs={"k": 10})

# Load ESG scores JSON (if you still want JSON lookup)
json_scores_path = os.path.join(
    "C:/Users/lgspa/Downloads/esg_bot_starter_kit/esg_bot/data/esg_scores.json"
)
if not os.path.exists(json_scores_path):
    raise FileNotFoundError(f"ESG scores JSON not found: {json_scores_path}")

with open(json_scores_path, "r", encoding="utf-8") as f:
    esg_scores = json.load(f)

# Load ESG data from CSV
csv_path = os.path.join(
    "C:/Users/lgspa/Downloads/esg_bot_starter_kit/esg_bot/data/esg_scores.csv"
)
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"CSV file not found: {csv_path}")

df = pd.read_csv(csv_path)

# Create SmartDataframe with PandasAI
sdf = SmartDataframe(df, config={"api_token": pandasai_api_key})

# Prompts
question_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are an ESG expert. Use the context below to answer the question.
If the answer is not present, say "I don't know."

Context:
---------
{context}

Question:
---------
{question}

Answer:
"""
)

combine_prompt = PromptTemplate(
    input_variables=["summaries", "question"],
    template="""
You are an ESG expert combining partial answers below into a single answer.

Question:
---------
{question}

Partial Answers:
---------
{summaries}

Answer:
"""
)

# Groq LLM for retrieval
llm_rag = ChatGroq(
    api_key=groq_api_key,
    model_name="llama3-8b-8192"
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm_rag,
    retriever=retriever,
    chain_type="map_reduce",
    chain_type_kwargs={
        "question_prompt": question_prompt,
        "combine_prompt": combine_prompt,
    }
)

def try_get_score_from_json(query: str) -> Optional[str]:
    """
    Try to answer using the JSON scores.
    """
    query_lower = query.lower()
    if "score" in query_lower or "esg" in query_lower:
        for company in esg_scores:
            if company.lower() in query_lower:
                data = esg_scores[company]
                return (
                    f"## ESG Scores for **{company}**\n\n"
                    f"- **Environment:** {data['environment']}\n"
                    f"- **Social:** {data['social']}\n"
                    f"- **Governance:** {data['governance']}\n"
                    f"- **Overall Score:** {data['score']}"
                )
    return None

def get_esg_answer(query: str) -> str:
    """
    First try JSON lookup.
    If question asks to visualize, use PandasAI.
    Otherwise use RAG retrieval.
    """
    if any(word in query.lower() for word in ["plot", "visualize", "chart", "graph"]):
        return sdf.chat(query)

    json_answer = try_get_score_from_json(query)
    if json_answer:
        return json_answer

    return qa_chain.run(query)
