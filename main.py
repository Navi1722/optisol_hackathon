import os
import json
import pandas as pd
from typing import Optional
from docx import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from pandasai.smart_dataframe import SmartDataframe
from dotenv import load_dotenv


load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
pandasai_api_key = os.getenv("PANDASAI_API_KEY")

if not groq_api_key or not pandasai_api_key:
    raise ValueError("Both GROQ_API_KEY and PANDASAI_API_KEY must be set in .env")


embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectordb = Chroma(
    persist_directory="optisol/rag/vector_store",
    collection_name="esg_collection",
    embedding_function=embedding_model,
)

retriever = vectordb.as_retriever(search_kwargs={"k": 10})


json_scores_path = "data/esg_scores.json"
csv_path = "data/esg_scores.csv"

with open(json_scores_path, "r", encoding="utf-8") as f:
    esg_scores = json.load(f)

df = pd.read_csv(csv_path)


sdf = SmartDataframe(df, config={"api_token": pandasai_api_key})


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


llm_rag = ChatGroq(
    api_key=groq_api_key,
    model_name="meta-llama/llama-4-maverick-17b-128e-instruct"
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
    Determine which tool to use:
    - JSON lookup first
    - PandasAI SmartDataframe for plots/charts
    - Groq RAG for all other queries
    """
    if any(word in query.lower() for word in ["plot", "visualize", "chart", "graph"]):
        return sdf.chat(query)

    json_answer = try_get_score_from_json(query)
    if json_answer:
        return json_answer

    return qa_chain.run(query)


doc = Document()
doc.add_heading("Automated ESG Report", 0)

summary_query = "Summarize the ESG data across all companies"
summary = get_esg_answer(summary_query)
doc.add_heading("Executive Summary", level=1)
doc.add_paragraph(summary)

# Dataset Insights & Charts
doc.add_heading("Dataset Insights & Charts", level=1)
dataset_insights = get_esg_answer("Summarize key findings from the ESG dataset")
doc.add_paragraph(dataset_insights)

# Optional: generate chart image from PandasAI
try:
    chart_output = sdf.chat("Generate a bar chart of all numeric ESG scores and save as 'esg_chart.png'")
    doc.add_picture("esg_chart.png", width=docx.shared.Inches(5))
except Exception as e:
    print(f"Chart generation failed: {e}")

# Save report
output_file = "Automated_ESG_Report_PandasAI_Groq.docx"
doc.save(output_file)
print(f"Report generated successfully: {output_file}")

# -----------------------------
# 9️⃣ Interactive usage
# -----------------------------
# Example query:
answer = get_esg_answer("What is the ESG score of Mastercard and plot Environment vs Governance?")
print(answer)
