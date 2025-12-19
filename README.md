# GitDoc - Autonomous Knowledge Base Builder 🤖📚

GitDoc is an AI-powered documentation engine that automatically transforms any GitHub repository into a structured, context-aware Knowledge Base. Unlike simple file-by-file generators, GitDoc understands the **architectural lineage** of your project, documenting dependencies first to provide rich context for higher-level modules.

## ✨ Key Features

- **Architectural Mapping**: Uses a Directed Acyclic Graph (DAG) to map project dependencies.
- **Agentic Resolution**: Employs LLMs to resolve fuzzy imports (e.g., mapping `import shared` to `src/core/shared.py`).
- **Contextual Documentation**: When documenting a file, the agent "reads" the documentation of its dependencies to provide deeper technical insights.
- **Topological Processing**: Processes files in logical batches (bottom-up) to ensure no documentation is built in a vacuum.
- **Global Synthesis**: Automatically generates a high-level project overview (Wiki Homepage) once all files are documented.
- **Parallel Execution**: Utilizes multi-threading for fast, concurrent documentation generation.

## 🚀 Setup & Installation

This project uses [**uv**](https://github.com/astral-sh/uv) for fast, reliable Python dependency management.

### 1. Prerequisites

- Python 3.12+
- `uv` installed ([Install guide](https://github.com/astral-sh/uv#installation))
- An OpenAI API Key (configured in your environment)

### 2. Clone the Project

```bash
git clone <this-repo-url>
cd git-doc
```

### 3. Install Dependencies

Simply run `uv sync` to create a virtual environment and install all required packages:

```bash
uv sync
```

## 🛠️ Usage

### Run the Documentation Agent

Launch the agent using `uv run`. It will prompt you for the URL of the GitHub repository you wish to document.

```bash
uv run main.py
```

### Output

The generated documentation will be saved in the `./wiki_output` directory:
- Individual files: `./wiki_output/path/to/file.py.md`
- Project Overview: `./wiki_output/Global_Overview.md`

## ⚙️ How it Works (The "General Sense")

1. **Cloning**: The agent clones the target repo into a temporary directory.
2. **Analysis**: It scans for code files and extracts semi-structured imports.
3. **Graph Building**: A specialized agent maps these imports to actual files, building a dependency graph.
4. **Batching**: The system calculates "generations" of files using topological sorting.
5. **Documentation**:
    - **Batch 0**: Documents core utilities/constants (no dependencies).
    - **Batch 1+**: Documents complex logic, passing the Batch 0 summaries as context.
6. **Synthesis**: A final architect agent reviews all summaries to write a cohesive project overview.


