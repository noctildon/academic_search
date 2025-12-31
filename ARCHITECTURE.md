# Academic Search System - Architecture

This document describes the refactored architecture of the academic search system.

## Overview

The system has been refactored from a monolithic `main.py` into a modular structure with clear separation of concerns. This makes the codebase more maintainable, testable, and easier to understand.

## Directory Structure

```
academic_search/
├── main.py                    # Entry point - orchestrates the system
├── config/                    # Configuration management
│   ├── __init__.py
│   ├── settings.py           # Environment validation
│   ├── models.py             # LLM model configurations
│   └── database.py           # Database setup (SQLite, LanceDB)
├── agents/                    # Agent definitions
│   ├── __init__.py
│   ├── instructions.py       # Agent instruction templates
│   ├── search_agent.py       # Search agent configuration
│   └── synthesis_agent.py    # Synthesis agent configuration
├── workflows/                 # Workflow logic
│   ├── __init__.py
│   └── synthesis_workflow.py # Synthesis step and workflow setup
├── utils/                     # Utility functions
│   ├── __init__.py
│   └── deduplication.py      # Paper deduplication logic
└── tools/                     # Academic search tools
    ├── __init__.py
    ├── article_retrieval.py
    ├── semantic_scholar_search.py
    └── citation_graph.py
```

## Module Responsibilities

### `config/` - Configuration Management

**Purpose**: Centralize all configuration and initialization logic

- **`settings.py`**: Environment variable validation and API key checking
- **`models.py`**: Factory functions for creating LLM model instances
  - `get_chat_llm()` - GitHub Models for chat
  - `get_search_model()` - OpenRouter model for search
  - `get_synthesis_model()` - OpenRouter model for synthesis
- **`database.py`**: Database setup and initialization
  - `get_memories_db()` - SQLite database for agent memories
  - `get_embedder()` - OpenAI embedder for vector operations
  - `get_knowledge_base()` - LanceDB knowledge base with hybrid search

### `agents/` - Agent Definitions

**Purpose**: Define and configure intelligent agents

- **`instructions.py`**: Contains instruction templates for each agent
  - `SEARCH_AGENT_INSTRUCTIONS` - Search agent behavior
  - `SYNTHESIS_AGENT_INSTRUCTIONS` - Synthesis agent behavior
- **`search_agent.py`**: Factory for creating search agent
  - Initializes academic search tools (arXiv, Semantic Scholar, etc.)
  - Configures agent for JSON output
- **`synthesis_agent.py`**: Factory for creating synthesis agent
  - Configures follow-up search capabilities
  - Enables knowledge base search and memory

### `workflows/` - Workflow Logic

**Purpose**: Define multi-step research workflows

- **`synthesis_workflow.py`**: Academic research workflow
  - `create_synthesis_step()` - Custom step function that:
    - Validates and processes search results
    - Deduplicates papers
    - Ingests top papers into knowledge base
    - Formats citations
    - Runs synthesis agent
  - `create_academic_workflow()` - Chains search and synthesis steps

### `utils/` - Utility Functions

**Purpose**: Reusable helper functions

- **`deduplication.py`**: Paper deduplication by title, DOI, and arXiv ID

### `main.py` - Entry Point

**Purpose**: Orchestrate the entire system

The refactored `main.py` is now clean and focused:
1. Validates environment
2. Initializes models and databases
3. Creates agents
4. Sets up workflow
5. Starts AgentOS server

## Benefits of This Architecture

### 1. **Separation of Concerns**
Each module has a single, well-defined responsibility:
- Config handles setup
- Agents handle AI behavior
- Workflows handle orchestration
- Utils provide shared functionality

### 2. **Improved Testability**
Each module can be tested independently:
```python
# Test database initialization
from config.database import get_memories_db
db = get_memories_db()

# Test agent creation
from agents import create_search_agent
from config import get_search_model
agent = create_search_agent(get_search_model())
```

### 3. **Better Code Reusability**
Components can be easily reused in other contexts:
```python
# Use the search agent in a different workflow
from agents import create_search_agent
from config import get_search_model

my_search_agent = create_search_agent(get_search_model())
```

### 4. **Easier Maintenance**
Want to change how citations work? Update `workflows/synthesis_workflow.py`
Want to add a new model? Update `config/models.py`
Want to change agent behavior? Update `agents/instructions.py`

### 5. **Clear Dependencies**
The import structure makes dependencies explicit:
```python
# main.py imports
from config import validate_environment, get_search_model, ...
from agents import create_search_agent, create_synthesis_agent
from workflows import create_synthesis_step, create_academic_workflow
```

## Key Design Patterns

### Factory Pattern
Used for creating models, databases, and agents:
```python
def get_search_model():
    """Factory function for search model"""
    return OpenRouter(...)
```

### Dependency Injection
Functions accept their dependencies as parameters:
```python
def create_search_agent(model):
    """Agent depends on model instance"""
    return Agent(model=model, ...)
```

### Configuration as Code
All configuration is in Python code, not config files:
- Easy to version control
- Type-safe
- Can use conditionals and logic

## Usage Examples

### Running the System
```bash
# Standard usage
uv run main:app

# With custom port
uv run main:app --port 8000
```

### Extending the System

#### Add a New Model
Edit `config/models.py`:
```python
def get_my_new_model():
    return OpenRouter(
        id="my-provider/my-model",
        api_key=os.getenv("MY_API_KEY"),
    )
```

#### Add a New Agent
Create `agents/my_agent.py`:
```python
from agno.agent import Agent

def create_my_agent(model, tools):
    return Agent(
        name="MyAgent",
        model=model,
        tools=tools,
        instructions="..."
    )
```

#### Modify Workflow Logic
Edit `workflows/synthesis_workflow.py` to change how papers are processed or citations are formatted.

## Migration Notes

The refactoring maintains 100% backward compatibility:
- Same API endpoints
- Same behavior
- Same functionality
- Just better organized!

All original functionality from the monolithic `main.py` has been preserved and organized into logical modules.
