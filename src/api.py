from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.vector_store import load_index
from src.retrieval import get_retrieval_chain

app = FastAPI(title="Agentic PDF QA System")

class QueryRequest(BaseModel):
    question: str

class Source(BaseModel):
    source: str
    page: int

class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    vector_store = load_index()
    if not vector_store:
        raise HTTPException(status_code=500, detail="Index not found. Please run ingestion first.")
    
    chain = get_retrieval_chain(vector_store)
    try:
        response = chain({"query": request.question})
        
        sources = []
        for doc in response.get('source_documents', []):
            sources.append(Source(
                source=doc.metadata.get('source', 'Unknown'),
                page=doc.metadata.get('page', 0)
            ))
            
        return QueryResponse(answer=response['result'], sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"message": "Welcome to the Agentic PDF QA System API"}
