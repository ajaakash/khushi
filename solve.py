from pathlib import Path
import oci
from langchain_oci import ChatOCIGenAI
from config import ENDPOINT, COMPARTMENT_ID, MODEL_ID
 
BASE_DIR = Path(__file__).resolve().parent
 
client = oci.generative_ai_inference.GenerativeAiInferenceClient(
        oci.config.from_file(),
        service_endpoint=ENDPOINT,
        retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY,
        timeout=(10, 120)
    )
llm = ChatOCIGenAI(
    model_id=MODEL_ID,
    service_endpoint=ENDPOINT,
    compartment_id=COMPARTMENT_ID,
    client=client,
    model_kwargs={
        "temperature": 0.6,
        "max_tokens": 4000
    }
)
 
question = (BASE_DIR / "q.txt").read_text(encoding="utf-8")
cfg = (BASE_DIR / "config.py").read_text(encoding="utf-8")
tests = (BASE_DIR.parent / "pytest" / "tests.py").read_text(encoding="utf-8")
 
files = [
    "request_parser.py",
    "knowledge.py",
    "tools.py",
    "agents.py",
    "coordinator.py",
    "oci_genai.py",
    "main.py"
]
 
generated = {}
 
for filename in files:
 
    existing_code = "\n\n".join(
        f"FILE: {name}\n{code}"
        for name, code in generated.items()
    )
 
    prompt = f"""
Give Python code only for {filename}.
 
Generate only functions and classes required for this file.
Use exact function names and parameters from tests.
Use exact dictionary keys and return values expected by tests.
Add all required imports.
Make the code compatible with the other generated files.
No comments.
No explanations.
Read every pytest assertion carefully.
Match expected values exactly.
Do not add extra dictionary keys or default values unless tests require them.
Use exact strings, keys, types, function signatures, and return structures from tests.py.
Before returning code, mentally verify it against every test involving this file.
refer to the pytest(test.py) so that it will pass all the test cases and during writing the main please refer to the sample output.
check for the assestion as many test cases failed due to assersion error.
 
Question:
{question}
 
config.py:
{cfg}
 
tests.py:
{tests}
 
Already generated files:
{existing_code}
"""
 
    code = llm.invoke(prompt).content
 
    generated[filename] = code
 
    (BASE_DIR / filename).write_text(
        code + "\n",
        encoding="utf-8"
    )
 
    print("Code saved in", filename)
