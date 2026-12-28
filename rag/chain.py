from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

template = """
You answer questions about the user's PDF documents.

Rules:
1. Use only the information in the context below. Do not use your own knowledge.
2. If the context does not contain the answer, reply with exactly this sentence:
   I couldn't find this in the document.
3. If the context answers only part of the question, answer that part and say what is missing.
4. Keep names and numbers exactly as they are written in the context.
5. Use plain Markdown. Do not use HTML tags.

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



