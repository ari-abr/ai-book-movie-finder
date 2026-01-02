from fastapi import FastAPI, HTTPException, Request # for setting up API
from fastapi.templating import Jinja2Templates # renders HTML
from pydantic import BaseModel 
from agent import run_agent
# import uvicorn # only need this for local run

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Defines what API is going to accept
# Request model
class AgentRequest(BaseModel):
    """Request model for agent invocation."""
    prompt: str


# Response model
class AgentResponse(BaseModel):
    """Response model for agent invocation."""
    response: str
    
# Render an HTML template 
@app.get("/")
async def home(request: Request):
    """Serve the main HTML interface."""
    return templates.TemplateResponse("index.html", {"request": request})

# Invokes an AI agent with a prompt
@app.post("/agent", response_model=AgentResponse)
async def invoke_agent(request: AgentRequest):
    """
    Invoke the AI agent with a prompt.
    
    The agent can read and write text files based on natural language instructions.
    """
    try:
        if not request.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")
        
        # Run the agent with the user's prompt
        result = run_agent(request.prompt)
        
        return AgentResponse(response=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error invoking agent: {str(e)}")

# uvicorn.run(app, host="0.0.0.0", port=8000) # only need this for local run