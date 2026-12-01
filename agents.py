
import copy
from typing import Any, Dict
import knowledge
import tools
import config

def make_message(sender: str, receiver: str, task: str, payload: Dict) -> Dict:
    return {
        "from": sender,
        "to": receiver,
        "task": task,
        "payload": copy.deepcopy(payload)
    }

class PolicyAgent:
    def __init__(self, llm, embedder, index):
        self.name = "policy"
        self.llm = llm
        self.embedder = embedder
        self.index = index

    def handle(self, message: Dict) -> Dict:
        hits = knowledge.retrieve(self.index, message["payload"]["question"], self.embedder)
        if not hits:
            return {
                "from": "policy",
                "status": "no_answer",
                "answer": config.FALLBACK,
                "data": []
            }
        
        context = '\n'.join(f'[{hit["chunk_id"]}] {hit["text"]}' for hit in hits)
        prompt = config.POLICY_PROMPT.format(context=context, question=message["payload"]["question"])
        answer = self.llm.invoke(prompt).content.strip()
        
        return {
            "from": "policy",
            "status": "answered",
            "answer": answer,
            "data": [hit["chunk_id"] for hit in hits]
        }

class ClinicAgent:
    def __init__(self, llm, desk):
        self.name = "clinic"
        self.llm = llm
        self.desk = desk
        self.tools = tools.make_tools(desk)

    def handle(self, message: Dict) -> Dict:
        out = tools.run_tool(self.tools, message["task"], message["payload"])
        if not out["ok"]:
            return {
                "from": "clinic",
                "status": "failed",
                "answer": f"Request failed: {out['error']}",
                "data": None
            }
        
        result = out["result"]
        prompt = config.NOTE_PROMPT.format(task=message["task"], result=result)
        answer = self.llm.invoke(prompt).content.strip()
        
        status = result.get("status", "done")
        return {
            "from": "clinic",
            "status": status,
            "answer": answer,
            "data": result
        }

#coordinator
import copy
from typing import Dict, List

import agents
import config
import request_parser

class Coordinator:
    def __init__(self, policy_agent, clinic_agent):
        self.policy_agent = policy_agent
        self.clinic_agent = clinic_agent
        self.log = []

    def process(self, text: str) -> Dict:
        request = request_parser.parse_request(text)
        missing = request_parser.missing_fields(request)
        if missing:
            return {
                "request": text,
                "priority": request["priority"],
                "agent": None,
                "status": "invalid",
                "answer": f"Missing: {','.join(missing)}"
            }
        
        if request["intent"] == "policy":
            message = agents.make_message("coordinator", "policy", "answer_policy", {
                "patient_id": request["patient_id"],
                "question": request["question"]
            })
            reply = self.policy_agent.handle(message)
        else:
            task = "check_insurance" if request["intent"] == "insurance" else "book_appointment"
            payload = {"patient_id": request["patient_id"]}
            if request["intent"] == "appointment":
                payload["day"] = request["day"]
                payload["priority"] = request["priority"]
            message = agents.make_message("coordinator", "clinic", task, payload)
            reply = self.clinic_agent.handle(message)
        
        self.log.extend([message, reply])
        return {
            "request": text,
            "priority": request["priority"],
            "agent": message["to"],
            "status": reply["status"],
            "answer": reply["answer"]
        }

    def run_batch(self, texts: List[str]) -> List[Dict]:
        results = []
        urgent = [t for t in texts if "urgent" in request_parser.parse_request(t)["priority"]]
        normal = [t for t in texts if "normal" in request_parser.parse_request(t)["priority"]]
        for text in urgent + normal:
            results.append(self.process(text))
        return results

def summarize(results: List[Dict]) -> Dict:
    summary = {}
    for result in results:
        status = result["status"]
        summary[status] = summary.get(status, 0) + 1
    return dict(sorted(summary.items()))

