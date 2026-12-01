#change name according to question
import re
from copy import deepcopy
from typing import Dict, List

import config

def parse_request(text: str) -> Dict[str, str]:
    text = text.strip()
    patient_id_match = re.match(r"([A-Z]{2}-\d{3}):? *(.*)$", text)
    patient_id = patient_id_match.group(1) if patient_id_match else None
    question = (patient_id_match.group(2).strip() if patient_id_match else text).strip()
    
    intent = "appointment" if "book" in question.lower() else "insurance" if "insurance" in question.lower() else "policy"
    day = re.search(r"\bon (monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", question.lower())
    day = day.group(1) if day else None
    
    priority = "urgent" if any(word in question.lower() for word in config.URGENT_WORDS) else "normal"
    
    return {
        "patient_id": patient_id,
        "intent": intent,
        "day": day,
        "priority": priority,
        "question": question
    }

def missing_fields(request: Dict[str, str]) -> List[str]:
    missing = []
    if request["patient_id"] is None:
        missing.append("patient_id")
    if request["intent"] == "appointment" and request["day"] is None:
        missing.append("day")
    return missing
#tools
import copy
from typing import Any, Callable, Dict

import config

class ClinicDesk:
    def __init__(self, slots=None, patients=None):
        self.slots = copy.deepcopy(slots or config.SLOTS)
        self.patients = copy.deepcopy(patients or config.PATIENTS)
        self.appointments = []
        self.appt_id = config.FIRST_APPT_ID

    def check_insurance(self, patient_id: str) -> Dict:
        if patient_id not in self.patients:
            raise ValueError(f"Unknown patient: {patient_id}")
        patient = self.patients[patient_id]
        return {
            "patient_id": patient_id,
            "owner": patient["owner"],
            "plan": patient["plan"],
            "insured": patient["insured"]
        }

    def book_appointment(self, patient_id: str, day: str, priority: str = "normal") -> Dict:
        if patient_id not in self.patients:
            raise ValueError(f"Unknown patient: {patient_id}")
        if day not in self.slots or self.slots[day] <= 0:
            return {"status": "unavailable", "day": day}
        
        self.slots[day] -= 1
        appt = {
            "status": "booked",
            "appt_id": f"APT-{self.appt_id}",
            "patient_id": patient_id,
            "owner": self.patients[patient_id]["owner"],
            "day": day,
            "priority": priority
        }
        self.appointments.append(appt)
        self.appt_id += 1
        return appt

def make_tools(desk: ClinicDesk) -> Dict[str, Callable]:
    return {
        "check_insurance": desk.check_insurance,
        "book_appointment": desk.book_appointment
    }

def run_tool(tools: Dict[str, Callable], name: str, args: Dict[str, Any]) -> Dict:
    if name not in tools:
        return {"ok": False, "error": f"unknown tool: {name}"}
    try:
        result = tools[name](**args)
        return {"ok": True, "result": result}
    except (ValueError, TypeError) as e:
        return {"ok": False, "error": str(e)}


