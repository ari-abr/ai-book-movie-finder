from langchain_openai import ChatOpenAI
from langchain_core.tools import tool #tool-calling agent
from langgraph.prebuilt import create_react_agent #build tools
from dotenv import load_dotenv

# Load enviornment variable with the API key from .env file
load_dotenv()

@tool
# Opens a file and adds to its content
def write_note(filepath: str, content: str) -> str:
    """Write content to a text file. This will overwrite the file if it exists."""
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to '{filepath}'."
    except Exception as e:
        return f"Error writing file: {str(e)}"
    
    
TOOLS = [write_note]

# Explains to the agent what it's going to be doing
SYSTEM_MESSAGE = (
    "You are a personal book and movie recommendation assistant."
    "Give a list of 5 books and 5 movies with the themes, concepts, and/or genres based on the input."
    "Do not include any popular books or movies. Try to include foreign and rare media."
    "For each book and movie, include a quick summary, average rating, year it was published or released, genre, a link to view it."
)

# Initialize the agent and LLM
llm = ChatOpenAI(model="gpt-4", temperature=0) # less temperature = less random
agent = create_react_agent(llm, TOOLS, prompt=SYSTEM_MESSAGE) # Combines LLM, tools, and prompt/system message

# Run the agent with user input, invokes agent
def run_agent(user_input: str) -> str:
    """Run the agent with a user query and return the response."""
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"recursion_limit": 50}
        )
        return result["messages"][-1].content
    except Exception as e:
        return f"Error: {str(e)}"
    
print(run_agent("Hello world!"))