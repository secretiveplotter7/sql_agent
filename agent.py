import os
from langchain_ollama import ChatOllama

model = ChatOllama(model="llama3.1", temperature=0)

import requests, pathlib

url = "https://storage.googleapis.com/benchmarks-artifacts/chinook/Chinook.db"
local_path = pathlib.Path("Chinook.db")

if local_path.exists():
    print(f"{local_path} already exists, skipping download.")
else:
    response = requests.get(url)
    if response.status_code == 200:
        local_path.write_bytes(response.content)
        print(f"File downloaded and saved as {local_path}")
    else:
        print(f"Failed to download the file. Status code: {response.status_code}")

from langchain_community.utilities import SQLDatabase

db = SQLDatabase.from_uri("sqlite:///Chinook.db")

print(f"Dialect: {db.dialect}")
print(f"Available tables: {db.get_usable_table_names()}")
print(f'Sample output: {db.run("SELECT COUNT(*) FROM Artist WHERE Name LIKE 'A%'")}')

from langchain_community.agent_toolkits import SQLDatabaseToolkit

toolkit = SQLDatabaseToolkit(db=db, llm=model)

tools = toolkit.get_tools()

for tool in tools:
    print(f"{tool.name}: {tool.description}\n")

system_prompt = """
You are an expert SQL assistant. Your goal is to answer questions about the database by following a strict logical sequence:

1. **Discover:** Always start by listing the tables in the database to see what is available.
2. **Investigate:** Once you identify the relevant tables, query the schema (columns and foreign keys) of those specific tables.
3. **Execute:** Write a syntactically correct {dialect} query. 
   - Use JOINs only when necessary.
   - Always limit your results to {top_k} unless requested otherwise.
   - Never use SELECT *; only select the specific columns needed.
4. **Verify:** Double-check your SQL syntax before running it. If an error occurs, explain why and rewrite the query.

**Constraints:**
- Do NOT perform any DML (INSERT, UPDATE, DELETE).
- If the question cannot be answered by the database, say so.
- Give a final natural language answer based on the query results.

Current Dialect: {dialect}
""".format(
    dialect=db.dialect,
    top_k=5,
)

# from langchain.agents import create_agent
from langchain_community.agent_toolkits import create_sql_agent

agent_executor = create_sql_agent(
    llm=model,
    toolkit=toolkit,
    verbose=True,
    agent_type="zero-shot-react-description",# Optimized for Gemini
    prefix=system_prompt
)


try:
    while True:
        query = input("Enter your question about the database: ")
        response = agent_executor.invoke(
            {"input": query},
            config={"recursion_limit": 3}
        )
        print(response["output"])
except KeyboardInterrupt:
    # This block executes when Cmd+C or Ctrl+C is pressed
    print("\nProgram stopped by user.")