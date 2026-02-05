from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from src.config import GOOGLE_API_KEY, MODEL_NAME, TOP_K

def get_llm():
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not set")
    return ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=GOOGLE_API_KEY, temperature=0)

def get_retrieval_chain(vector_store):
    """
    Create a RetrievalQA chain with a strict prompt.
    """
    llm = get_llm()
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    
    prompt_template = """Answer the question based ONLY on the following context. 
If the answer is not in the context, say "I cannot answer this based on the provided documents".
Do not hallucinate or use outside knowledge.

Context:
{context}

Question: {question}

Answer:"""
    
    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )
    
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    return chain
