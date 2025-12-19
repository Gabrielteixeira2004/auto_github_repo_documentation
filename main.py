import os
import re
import json
import shutil
import stat
import logging
import concurrent.futures
import networkx as nx
from pathlib import Path
from typing import List, Dict, Optional

# --- IMPORTS ---
# Standard LangChain and OpenAI imports for agentic orchestration
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from git import Repo
from utils import authenticate_load_env

# --- CONFIGURATION ---
# Output directory for the generated wiki (Markdown files)
WIKI_DIR = Path("./wiki_output")
# Temporary directory where the target repository will be cloned
TEMP_REPO_DIR = Path("./temp_repo")
# Supported file extensions for analysis and documentation
CODE_EXTENSIONS = {'.py', '.js', '.ts', '.tsx', '.go', '.java', '.cpp', '.cs'}
# Number of parallel workers for documenting files
MAX_WORKERS = 5

# Basic logging setup to track the agent's progress
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

# --- WINDOWS FILE HANDLER ---
def remove_readonly(func, path, exc_info):
    """
    Error handler for shutil.rmtree.
    On Windows, git metadata files often have a read-only bit that prevents deletion.
    This function removes the read-only flag before retrying the deletion.
    """
    os.chmod(path, stat.S_IWRITE)
    func(path)

# --- AGENTIC GRAPH ENGINE ---
class AgenticRepoManager:
    """
    Manages the architectural understanding of the repository.
    It builds a Directed Acyclic Graph (DAG) of file dependencies to ensure
    files are documented in a logical order (bottom-up).
    """
    def __init__(self):
        # The dependency graph: Nodes are files, Edges are 'depends-on' relationships
        self.graph = nx.DiGraph()
        # A list of file batches (generations) for processing
        self.generations = []
        # Pointer to the current batch being processed
        self.current_gen_index = 0
        # List of all relevant code files found in the repo
        self.all_files = []
        # Note: LLM is initialized per-task to avoid premature API calls before env load
    
    def load_repo(self, repo_url: str):
        """
        Main entry point for repository analysis:
        1. Clones the remote repository.
        2. Maps all source files.
        3. Uses an agent to resolve code-level dependencies.
        4. Calculates a topological sort for batch processing.
        """
        # 1. Cleanup old data
        if TEMP_REPO_DIR.exists():
            shutil.rmtree(TEMP_REPO_DIR, onerror=remove_readonly)
        
        logging.info(f"Cloning {repo_url}...")
        Repo.clone_from(repo_url, TEMP_REPO_DIR)

        # 2. Map File Structure
        # We only look for files with extensions defined in CODE_EXTENSIONS
        self.all_files = []
        for item in TEMP_REPO_DIR.rglob("*"):
            if item.is_file() and item.suffix in CODE_EXTENSIONS:
                # We use Unix-style relative paths for consistency across OSes
                path_str = str(item.relative_to(TEMP_REPO_DIR)).replace('\\', '/')
                self.all_files.append(path_str)

        # 3. Build Graph using Agentic Resolution
        # This step connects files based on their imports
        self._build_graph_agentic()
        
        # 4. Calculate Topological Batches
        # Files with no dependencies go first, then files that depend on those, and so on.
        try:
            self.generations = list(nx.topological_generations(self.graph))
        except nx.NetworkXUnfeasible:
            # If there's a circular dependency, we fall back to a single flat batch
            logging.warning("Circular dependency detected. Processing all files in one batch.")
            self.generations = [self.all_files]
        
        logging.info(f"Lineage Analysis Complete. {len(self.generations)} generations planned.")

    def _resolve_imports_with_agent(self, file_path: str, imports: List[str]) -> Dict[str, str]:
        """
        Uses an LLM (as a specialist) to map raw import strings to actual project files.
        This is necessary because 'import utils' might refer to 'project/core/utils.py'.
        """
        if not imports: return {}
        
        # We use a reasoning-heavy model to ensure mapping accuracy
        llm = ChatOpenAI(model="gpt-5.1") 

        prompt = f"""
        TASK: Resolve Import Lineage.
        
        PROJECT FILE LIST:
        {json.dumps(self.all_files[:500], indent=2)} 
        (Full list truncated for context window if necessary)

        CURRENT FILE: {file_path}
        
        IMPORTS TO RESOLVE (from source code):
        {imports}

        INSTRUCTIONS:
        For each import, find the corresponding file from the PROJECT FILE LIST.
        Return a JSON object where keys are the import strings and values are the file paths.
        Map external libraries (like 'os' or 'requests') to null.
        """
        
        try:
            response = llm.invoke([
                SystemMessage(content="You are a Code Structure Specialist. Return ONLY valid JSON."),
                ("user", prompt)
            ])
            # Parse the response, stripping any markdown formatting if present
            content = response.content.replace('```json', '').replace('```', '').strip()
            return json.loads(content)
        except Exception as e:
            logging.warning(f"Agent failed to resolve imports for {file_path}: {e}")
            return {}

    def _build_graph_agentic(self):
        """
        Iterates through all files, extracts imports via regex, and asks the LLM
        to resolve those imports into a 'dependency lineage'.
        """
        logging.info("Resolving dependencies with Agent (this may take a moment)...")
        
        for f in self.all_files:
            self.graph.add_node(f)
            full_path = TEMP_REPO_DIR / f
            try:
                content = full_path.read_text(encoding='utf-8', errors='ignore')
                
                # Broad regex to capture various import styles (ES6, Python, etc.)
                raw_imports = re.findall(r'(?:from|import|require)\s+["\']?([\w\./\-_]+)["\']?', content)
                
                if raw_imports:
                    unique_imports = list(set(raw_imports))
                    # Map strings like 'shared/utils' to 'src/shared/utils.py'
                    resolved_map = self._resolve_imports_with_agent(f, unique_imports)
                    
                    for imp, resolved_path in resolved_map.items():
                        if resolved_path and resolved_path in self.all_files and resolved_path != f:
                            # Edge direction: Dependency -> Subject (bottom-up flow)
                            self.graph.add_edge(resolved_path, f)
            except Exception: pass

    def get_next_batch(self) -> List[str]:
        """
        Returns the next set of files that are ready to be documented.
        Ready means all their dependencies have already been processed in previous batches.
        """
        if self.current_gen_index < len(self.generations):
            batch = list(self.generations[self.current_gen_index])
            self.current_gen_index += 1
            return batch
        return []

# Singleton instance to hold the project state
manager = AgenticRepoManager()

# --- DOCUMENTATION WORKER ---

def process_single_file(file_path: str):
    """
    Orchestrates the LLM to write documentation for a specific file.
    Crucially, it passes summaries of DEPENDENCIES to the LLM so the documentation
    is context-aware (e.g., "This function uses the database connection defined in db.py").
    """
    try:
        llm = ChatOpenAI(model="gpt-5.1")
        full_path = TEMP_REPO_DIR / file_path
        code = full_path.read_text(encoding='utf-8', errors='ignore')

        # 1. Fetch Context from previously generated Wiki pages of dependencies
        context_parts = []
        try:
            # We look at the predecessors in the graph (the things this file depends on)
            deps = list(manager.graph.predecessors(file_path))
            for dep in deps:
                wiki_p = WIKI_DIR / f"{dep}.md"
                if wiki_p.exists():
                    # Pass a snippet of the dependency's documentation as context
                    summary = wiki_p.read_text(encoding='utf-8')[:1000]
                    context_parts.append(f"--- Dependency: {dep} ---\n{summary}\n")
        except: pass

        context_str = "\n".join(context_parts)

        # 2. Prompt for comprehensive documentation
        prompt = f"""
        You are a Technical Documentation Expert.
        
        ### CONTEXT (Summaries of the dependencies this file uses)
        {context_str}

        ### TARGET FILE: {file_path}
        
        ### CODE:
        {code}

        ### OUTPUT GUIDELINES:
        Generate a Markdown file including:
        1. **Overview**: High-level purpose of the file.
        2. **Lineage Analysis**: Specifically how it interacts with the listed dependencies.
        3. **Technical Reference**: Detailed breakdown of classes, methods, and functions.
        """
        
        response = llm.invoke([("user", prompt)])
        
        # 3. Save to output directory, preserving folder structure
        out_path = WIKI_DIR / f"{file_path}.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(response.content, encoding='utf-8')
        
        return file_path
    except Exception as e:
        logging.error(f"Failed to document {file_path}: {e}")
        return None

# --- TOOLS ---
# These tools are exposed to the LangChain Agent to orchestrate the workflow

@tool
def initialize_repo(repo_url: str) -> str:
    """
    Initializes the agent's state: clones the repo, analyzes dependencies, and plans batches.
    """
    try:
        manager.load_repo(repo_url)
        return f"Repo initialized. {len(manager.all_files)} files mapping complete. {len(manager.generations)} batches planned."
    except Exception as e:
        return f"Initialization failed: {e}"

@tool
def process_next_batch() -> str:
    """
    Triggers the parallel documentation generation for the next topological batch of files.
    Returns 'DONE' when all files are processed.
    """
    batch = manager.get_next_batch()
    if not batch: return "DONE"
    
    logging.info(f"Processing Batch {manager.current_gen_index}/{len(manager.generations)} ({len(batch)} files)...")
    
    # We use threads because the bottleneck is primarily I/O and Wait time for LLM responses
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_single_file, f): f for f in batch}
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            if res: results.append(res)
            
    return f"Batch complete. {len(results)} files documented."

@tool
def generate_project_overview() -> str:
    """
    After all individual files are documented, this tool synthesizes a global overview.
    It reads the summaries of the most important files to create a 'Wiki Homepage'.
    """
    summaries = []
    count = 0
    # Collect snippets from the newly created wiki
    for md_file in WIKI_DIR.rglob("*.md"):
        if count > 20: break 
        if md_file.name == "Global_Overview.md": continue
        
        content = md_file.read_text(encoding='utf-8')[:500]
        summaries.append(f"File: {md_file.name}\nSummary: {content}")
        count += 1
    
    llm = ChatOpenAI(model="gpt-5.1")
    prompt = f"""
    You are an Architect and Technical Writer.
    Based on these file summaries, create a 'Global_Overview.md'.
    This will be the homepage of the project documentation.
    Include the project's purpose, main architecture, and core modules.
    
    FILE SUMMARIES:
    {"\n".join(summaries)}
    """
    
    response = llm.invoke([("user", prompt)])
    
    (WIKI_DIR / "Global_Overview.md").write_text(response.content, encoding='utf-8')
    return "Global_Overview.md created."

# --- MAIN EXECUTION LOOP ---

def run_agent():
    """
    Orchestrates the autonomous agent that builds the Knowledge Base.
    """
    # Initialize environment and API keys
    authenticate_load_env()
    
    llm = ChatOpenAI(model="gpt-5.1")
    tools = [initialize_repo, process_next_batch, generate_project_overview]
    
    # Create the decision-maker agent
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are an Autonomous Knowledge Base Builder.\n"
            "Your goal is to build a complete technical documentation for a GitHub repository.\n"
            "1. Start by calling `initialize_repo` with the URL provided.\n"
            "2. Then, call `process_next_batch` repeatedly until it returns 'DONE'.\n"
            "3. Finally, call `generate_project_overview` to wrap up and create the home page.\n"
            "Work systematically and verify completion before stopping."
        )
    )

    repo_url = input("Enter GitHub Repo URL to document: ")
    print(f"--- Initiating Agent for {repo_url} ---")
    
    # Start the autonomous process
    agent.invoke({"messages": [("user", f"Build the documentation for {repo_url}")]})

if __name__ == "__main__":
    run_agent()