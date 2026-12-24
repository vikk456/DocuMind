from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

template = """
answer the question based on the context provided

Context:
{context}

Question:
{question}

Answer:
"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=template
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def execute_chain(docs, question):
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    pipeline = prompt | llm | StrOutputParser()
    return pipeline.invoke({
        "context": format_docs(docs),
        "question": question
    })



