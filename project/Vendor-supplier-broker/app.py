import json
import os
import random
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import gradio as gr
from openai import OpenAI

MODEL_NAME = "gpt-4o-mini"


@dataclass
class DocumentEvent:
    event_type: str
    description: str
    source_system: str
    payload: Dict[str, Any]
    timestamp: str


@dataclass
class TodoItem:
    title: str
    owner: str
    due: str
    priority: str
    details: Dict[str, Any]


WORKFLOWS = [
    {
        "label": "Purchase Requisition received -> Create PO",
        "event_type": "PR_RECEIVED",
        "summary": "Create PO and send to supplier",
    },
    {"label": "PO sent -> Await acknowledgement", "event_type": "PO_SENT", "summary": "Supplier confirms the PO"},
    {
        "label": "PO acknowledged -> Create ASN",
        "event_type": "PO_ACK_RECEIVED",
        "summary": "Supplier prepares shipment notice",
    },
    {
        "label": "ASN received -> Record goods receipt",
        "event_type": "ASN_RECEIVED",
        "summary": "Warehouse records receipt",
    },
    {
        "label": "Goods receipt recorded -> Receive invoice",
        "event_type": "GR_RECORDED",
        "summary": "AP expects invoice",
    },
    {"label": "Invoice received -> 3-way match", "event_type": "INVOICE_RECEIVED", "summary": "AP validates invoice"},
    {
        "label": "Payment sent -> Remittance advice",
        "event_type": "PAYMENT_SENT",
        "summary": "Treasury sends remittance",
    },
]

WORKFLOW_MAP = {
    "PR_RECEIVED": [
        {"title": "Create Purchase Order", "owner": "Procurement"},
        {"title": "Send PO to Supplier", "owner": "Procurement"},
    ],
    "PO_SENT": [
        {"title": "Await PO Acknowledgement", "owner": "Supplier"},
    ],
    "PO_ACK_RECEIVED": [
        {"title": "Create ASN", "owner": "Supplier"},
    ],
    "ASN_RECEIVED": [
        {"title": "Record Goods Receipt", "owner": "Warehouse"},
    ],
    "GR_RECORDED": [
        {"title": "Receive Invoice", "owner": "Accounts Payable"},
    ],
    "INVOICE_RECEIVED": [
        {"title": "Perform 3-way Match", "owner": "Accounts Payable"},
        {"title": "Approve for Payment", "owner": "Accounts Payable"},
    ],
    "PAYMENT_SENT": [
        {"title": "Send Remittance Advice", "owner": "Treasury"},
    ],
}

WORKFLOW_TEMPLATES = {
    "PR_RECEIVED": "PR received. {todo_title} (ref {reference}).",
    "PO_SENT": "PO sent. {todo_title}.",
    "PO_ACK_RECEIVED": "PO acknowledged. {todo_title}.",
    "ASN_RECEIVED": "ASN received. {todo_title}.",
    "GR_RECORDED": "Goods receipt recorded. {todo_title}.",
    "INVOICE_RECEIVED": "Invoice received. {todo_title}.",
    "PAYMENT_SENT": "Payment sent. {todo_title}.",
}
DEFAULT_TEMPLATE = "S2P task: {todo_title} (owner {owner}, ref {reference})."

MEANINGFUL_EVENTS = {"PO_SENT", "PO_ACK_RECEIVED", "ASN_RECEIVED", "INVOICE_RECEIVED", "PAYMENT_SENT"}
SUPPORTED_EVENT_TYPES = list(WORKFLOW_MAP.keys())


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_vendor_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "reference": payload.get("pr_number") or payload.get("reference"),
        "items": payload.get("lines", []),
        "requester": payload.get("requester"),
        "total": payload.get("total_amount"),
    }


def normalize_supplier_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "reference": payload.get("doc_ref") or payload.get("reference"),
        "items": payload.get("items", []),
        "requester": payload.get("buyer_contact"),
        "total": payload.get("amount"),
    }


def normalize_payload(payload: Dict[str, Any], source_system: str) -> Dict[str, Any]:
    if source_system == "vendor":
        return normalize_vendor_payload(payload)
    return normalize_supplier_payload(payload)


def translate_todos(todos: List[TodoItem], target_system: str) -> Dict[str, Any]:
    if target_system == "vendor":
        return {"todo_count": len(todos), "tasks": [asdict(t) for t in todos]}
    return {"count": len(todos), "todo": [asdict(t) for t in todos]}


def llm_detect_event_type(description: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return {"error": "Missing OPENAI_API_KEY"}
    client = OpenAI(api_key=api_key)
    system_prompt = (
        "You are a routing assistant for Source-to-Pay events. "
        "Return JSON with keys: event_type, reason. "
        "event_type must be one of the allowed values."
    )
    user_prompt = {
        "description": description,
        "payload": payload,
        "allowed_event_types": SUPPORTED_EVENT_TYPES,
    }
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_prompt)},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
    except Exception as exc:
        return {"error": f"LLM routing failed: {exc}"}
    event_type = data.get("event_type")
    if event_type not in SUPPORTED_EVENT_TYPES:
        return {"error": f"Unsupported event_type: {event_type}"}
    return {"event_type": event_type, "reason": data.get("reason", "")}


def llm_extract_payload(unstructured_text: str, source_system: str) -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return {"error": "Missing OPENAI_API_KEY"}
    client = OpenAI(api_key=api_key)
    system_prompt = (
        "Extract structured purchasing data from unstructured text. "
        "Return JSON with keys: reference, items, requester, total, notes. "
        "items must be a list of objects with sku, qty, price when available."
    )
    user_prompt = {
        "source_system": source_system,
        "unstructured_text": unstructured_text,
    }
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_prompt)},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
    except Exception as exc:
        return {"error": f"LLM extract failed: {exc}"}
    if not isinstance(data, dict) or "reference" not in data:
        return {"error": "LLM extract returned invalid payload"}
    return {"payload": data}


def llm_breakdown_todos(description: str, event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return {"error": "Missing OPENAI_API_KEY"}
    client = OpenAI(api_key=api_key)
    system_prompt = (
        "You break S2P events into actionable to-do items. "
        "Return JSON with keys: todos, reason. "
        "todos must be a list of objects with title, owner, priority."
    )
    user_prompt = {
        "description": description,
        "event_type": event_type,
        "payload": payload,
        "workflow_reference": WORKFLOW_MAP.get(event_type, []),
        "priority_values": ["low", "medium", "high"],
    }
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_prompt)},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
    except Exception as exc:
        return {"error": f"LLM breakdown failed: {exc}"}
    todos = data.get("todos")
    if not isinstance(todos, list) or not todos:
        return {"error": "LLM breakdown returned no todos"}
    return {"todos": todos, "reason": data.get("reason", "")}


def todos_from_workflow(event: DocumentEvent) -> List[TodoItem]:
    actions = WORKFLOW_MAP.get(event.event_type, [])
    return [
        TodoItem(
            title=action["title"],
            owner=action["owner"],
            due=_now_iso(),
            priority="medium",
            details={"source_event": event.event_type, "reference": event.payload.get("reference")},
        )
        for action in actions
    ]


def todos_from_llm(event: DocumentEvent, llm_todos: List[Dict[str, Any]]) -> List[TodoItem]:
    todos: List[TodoItem] = []
    for todo in llm_todos:
        todos.append(
            TodoItem(
                title=str(todo.get("title", "Follow up")),
                owner=str(todo.get("owner", "Broker")),
                due=_now_iso(),
                priority=str(todo.get("priority", "medium")),
                details={"source_event": event.event_type, "reference": event.payload.get("reference")},
            )
        )
    return todos


def ensure_normalized_payload(payload: Dict[str, Any], source_system: str) -> Dict[str, Any]:
    if all(key in payload for key in ["reference", "items", "requester", "total"]):
        return payload
    return normalize_payload(payload, source_system)


def _format_todo_report_markdown(todos: List[str], completed: List[bool]) -> str:
    lines = []
    for index, todo in enumerate(todos):
        title = f"~~{todo}~~" if completed[index] else todo
        lines.append(f"{index + 1}. {title}")
    return "\n".join(lines)


def run_todo_agent_stream(todo_titles: List[str]):
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        yield {"error": "Missing OPENAI_API_KEY"}
        return
    client = OpenAI(api_key=api_key)

    todos: List[str] = []
    completed: List[bool] = []

    def get_todo_report() -> str:
        return _format_todo_report_markdown(todos, completed)

    def create_todos(descriptions: List[str]) -> str:
        todos.extend(descriptions)
        completed.extend([False] * len(descriptions))
        return get_todo_report()

    def mark_complete(index: int, completion_notes: str) -> str:
        if 1 <= index <= len(todos):
            completed[index - 1] = True
        return get_todo_report()

    create_todos_json = {
        "name": "create_todos",
        "description": "Add new todos from a list of descriptions and return the full list",
        "parameters": {
            "type": "object",
            "properties": {"descriptions": {"type": "array", "items": {"type": "string"}}},
            "required": ["descriptions"],
            "additionalProperties": False,
        },
    }
    mark_complete_json = {
        "name": "mark_complete",
        "description": "Mark complete the todo at the given position (starting from 1) and return the full list",
        "parameters": {
            "type": "object",
            "properties": {
                "index": {"type": "integer"},
                "completion_notes": {"type": "string"},
            },
            "required": ["index", "completion_notes"],
            "additionalProperties": False,
        },
    }
    tools = [
        {"type": "function", "function": create_todos_json},
        {"type": "function", "function": mark_complete_json},
    ]

    def handle_tool_calls(tool_calls):
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            if tool_name == "create_todos":
                result = create_todos(**arguments)
            elif tool_name == "mark_complete":
                result = mark_complete(**arguments)
            else:
                result = {}
            results.append({"role": "tool", "content": json.dumps(result), "tool_call_id": tool_call.id})
        return results

    create_todos(todo_titles)
    yield {"report": get_todo_report(), "summary": ""}

    system_message = (
        "You are an agent that completes every todo item. "
        "Call mark_complete for each todo in order, providing short completion notes. "
        "When finished, respond with a brief summary."
    )
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": get_todo_report()},
    ]
    done = False
    while not done:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools,
        )
        choice = response.choices[0]
        finish_reason = choice.finish_reason
        if finish_reason == "tool_calls":
            message = choice.message
            tool_calls = message.tool_calls or []
            messages.append(message)
            messages.extend(handle_tool_calls(tool_calls))
            yield {"report": get_todo_report(), "summary": ""}
        else:
            final_message = choice.message.content or ""
            done = True
            yield {"report": get_todo_report(), "summary": final_message}


def process_event(
    description: str,
    source_system: str,
    target_system: str,
    payload: Dict[str, Any],
    unstructured_text: str = "",
    use_llm_breakdown: bool = False,
) -> Dict[str, Any]:
    extracted_payload = None
    if not payload and unstructured_text.strip():
        extraction = llm_extract_payload(unstructured_text, source_system)
        if "error" in extraction:
            return {"error": extraction["error"], "supported": SUPPORTED_EVENT_TYPES}
        extracted_payload = extraction["payload"]
        payload = extracted_payload
    routing = llm_detect_event_type(description or unstructured_text, payload)
    if "error" in routing:
        return {"error": routing["error"], "supported": SUPPORTED_EVENT_TYPES}
    event_type = routing["event_type"]
    normalized = ensure_normalized_payload(payload, source_system)
    event = DocumentEvent(
        event_type=event_type,
        description=description or unstructured_text,
        source_system=source_system,
        payload=normalized,
        timestamp=_now_iso(),
    )
    breakdown_reason = ""
    if use_llm_breakdown:
        breakdown = llm_breakdown_todos(description or unstructured_text, event_type, normalized)
        if "error" in breakdown:
            return {"error": breakdown["error"], "supported": SUPPORTED_EVENT_TYPES}
        todos = todos_from_llm(event, breakdown["todos"])
        breakdown_reason = breakdown.get("reason", "")
    else:
        todos = todos_from_workflow(event)
    translated = translate_todos(todos, target_system)
    result = {
        "event": asdict(event),
        "todos": [asdict(t) for t in todos],
        "translated": translated,
        "routing_reason": routing.get("reason", ""),
        "structured_payload": normalized,
        "todo_plan": [t.title for t in todos],
    }
    if extracted_payload:
        result["extracted_payload"] = extracted_payload
    if breakdown_reason:
        result["breakdown_reason"] = breakdown_reason
    return result


def send_pushover(message: str, title: Optional[str] = None, priority: int = 0) -> Dict[str, Any]:
    token = os.getenv("PUSHOVER_APP_TOKEN", "").strip() or os.getenv("PUSHOVER_TOKEN", "").strip()
    user = os.getenv("PUSHOVER_USER_KEY", "").strip() or os.getenv("PUSHOVER_USER", "").strip()
    if not token or not user:
        return {"status": "skipped", "reason": "Missing Pushover credentials"}
    data = {
        "token": token,
        "user": user,
        "message": message,
        "priority": str(priority),
    }
    if title:
        data["title"] = title
    encoded = urllib.parse.urlencode(data).encode("utf-8")
    request = urllib.request.Request("https://api.pushover.net/1/messages.json", data=encoded)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            body = response.read().decode("utf-8")
        return {"status": "sent", "response": body}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def parse_input(raw_text: str) -> Dict[str, Any]:
    raw_text = raw_text.strip()
    if not raw_text:
        return {"payload": {}, "unstructured_text": ""}
    try:
        data = json.loads(raw_text)
        if isinstance(data, dict):
            return {"payload": data, "unstructured_text": ""}
    except json.JSONDecodeError:
        pass
    return {"payload": {}, "unstructured_text": raw_text}


def render_email(event: Dict[str, Any], todos: List[Dict[str, Any]], direction: str) -> str:
    payload = event.get("payload", {})
    reference = payload.get("reference", "N/A")
    items = payload.get("items", [])
    lines = [f"Reference: {reference}"]
    if items:
        for item in items:
            sku = item.get("sku", "item")
            qty = item.get("qty", "?")
            price = item.get("price", "?")
            lines.append(f"- {sku}: qty {qty} @ {price}")
    else:
        lines.append("- No item details provided")
    todo_lines = [f"- {t.get('title')} (owner: {t.get('owner')})" for t in todos]
    if direction == "vendor->supplier":
        header = "Subject: Order Update"
        body_intro = "Hello Supplier,"
    else:
        header = "Subject: Supplier Update"
        body_intro = "Hello Vendor,"
    body = "\n".join([body_intro, "", "Details:", *lines, "", "Next steps:", *todo_lines, "", "Thanks,"])
    return "\n".join([header, "", body])


def build_notification_message(event: Dict[str, Any], direction: str) -> str:
    event_type = event.get("event_type", "")
    reference = event.get("payload", {}).get("reference", "N/A")
    if direction == "vendor->supplier":
        return f"Vendor update: {event_type} (ref {reference})"
    return f"Supplier update: {event_type} (ref {reference})"


def app_handler(
    raw_input: str,
    direction: str,
    send_notifications: bool,
    notification_title: str,
):
    parsed = parse_input(raw_input)
    payload = parsed["payload"]
    unstructured_text = parsed["unstructured_text"]
    if direction == "vendor->supplier":
        source_system = "vendor"
        target_system = "supplier"
    else:
        source_system = "supplier"
        target_system = "vendor"
    result = process_event(
        description=raw_input,
        source_system=source_system,
        target_system=target_system,
        payload=payload,
        unstructured_text=unstructured_text,
        use_llm_breakdown=True,
    )
    todo_updates = ""
    email_text = ""
    if "error" in result:
        yield todo_updates, json.dumps(result, indent=2), email_text
        return
    email_text = render_email(result.get("event", {}), result.get("todos", []), direction)
    planned = result.get("todo_plan", [])
    if planned:
        plan_lines = "\n".join([f"- {title}" for title in planned])
        todo_updates = "**Planned to-do:**\n" + plan_lines
    else:
        todo_updates = "**Planned to-do:**\n- No tasks generated"
    base_json = json.dumps(result, indent=2)
    json_text = base_json
    yield todo_updates, json_text, email_text
    for completion in run_todo_agent_stream([t["title"] for t in result.get("todos", [])]):
        if "error" in completion:
            result["completion"] = completion
            yield todo_updates, json.dumps(result, indent=2), email_text
            return
        report = completion.get("report", "")
        todo_updates = "**Todo list (live):**\n" + report if report else "No todo updates available."
        if completion.get("summary"):
            result["completion_summary"] = completion.get("summary")
        if send_notifications:
            event_type = result["event"]["event_type"]
            if event_type in MEANINGFUL_EVENTS and "notification" not in result:
                message = build_notification_message(result["event"], direction)
                result["notification"] = send_pushover(message, title=notification_title or "S2P Broker")
        json_text = (
            json.dumps(result, indent=2)
            if result.get("completion_summary") or result.get("notification")
            else base_json
        )
        yield todo_updates, json_text, email_text


workflow_list = "\n".join([f"- {w['label']}: {w['summary']}" for w in WORKFLOWS])
description = (
    "Paste either JSON or a plain email in the input box. "
    "The app detects the format, structures the data, and updates the todo plan in real time.\n\n"
    "Workflows:\n"
    f"{workflow_list}"
)

custom_css = """
.gradio-container {
    font-family: "Space Grotesk", "IBM Plex Sans", "Segoe UI", sans-serif;
}
.todo-box {
    background: #f8f5ef;
    border: 1px solid #e2d9cc;
    border-radius: 12px;
    padding: 12px;
    min-height: 240px;
    color: #2b2b2b;
}
.todo-box * {
    color: #2b2b2b !important;
}
.todo-box del {
    color: #2b2b2b !important;
    text-decoration-color: #2b2b2b;
}
.todo-box ul,
.todo-box ol {
    margin: 0;
    padding-left: 20px;
}
"""

demo = gr.Interface(
    fn=app_handler,
    inputs=[
        gr.Textbox(label="Input (JSON or email)", value=""),
        gr.Dropdown(["vendor->supplier", "supplier->vendor"], value="vendor->supplier", label="Direction"),
        gr.Checkbox(label="Send Pushover notifications", value=False),
        gr.Textbox(label="Notification title (optional)", value="S2P Broker"),
    ],
    outputs=[
        gr.Markdown(label="Todo list updates", elem_classes=["todo-box"]),
        gr.Textbox(label="Result (JSON)", lines=20),
        gr.Textbox(label="Email version", lines=10),
    ],
    title="S2P Broker To-Do Generator",
    description=description,
    css=custom_css,
)


if __name__ == "__main__":
    demo.launch(share=True)
