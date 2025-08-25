from typing import Optional, Dict, Any
from pydantic import BaseModel

class QueryRequest(BaseModel):
    query: str
    forceRefresh: Optional[bool] = False
    user_id: Optional[str] = "default"

class QueryResponse(BaseModel):
    response: str
    metadata: Dict[str, Any]