# ui.py (replace file with this)
import os
import json
import gradio as gr
import requests

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("SOC_API_KEY", "")
SHARE = os.getenv("UI_SHARE", "false").lower() == "true"

def headers():
    return {"X-API-Key": API_KEY} if API_KEY else {}

def call(path: str, payload: dict):
    url = f"{API_BASE}{path}"
    r = requests.post(url, json=payload, headers=headers(), timeout=30)
    if r.status_code != 200:
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = r.text
        raise gr.Error(f"{path} failed: {detail}")
    return r.json()

def ui_ask(question: str):
    data = call("/ask", {"question": question})
    answer = data["answer"]
    lines = []
    for d in data["top_context"]:
        name = d.get("name")
        ext = d.get("external_ids") or []
        tacts = d.get("tactics") or []
        tid = next((x for x in ext if str(x).upper().startswith("T")), None)
        if name and tid:
            lines.append(f"- {name} | {tid} | {', '.join(tacts)}")
    return answer, "\n".join(lines)

def ui_map(evidence: str):
    data = call("/map_to_mitre", {"evidence": evidence})
    rows = []
    for t in data["techniques"]:
        rows.append([
            t.get("technique_id"),
            t.get("name"),
            "",  # tactics shown in context below
            (t.get("snippet") or "")[:160]
        ])
    return rows[:5]

def ui_suggest(log_excerpt: str, siem: str):
    data = call("/suggest_queries", {"log_excerpt": log_excerpt, "siem": siem})
    return "\n".join(data["queries"])

with gr.Blocks(title="AI SOC Copilot (Hardened MVP)") as demo:
    with gr.Row():
        api_key_box = gr.Textbox(label="API Key (X-API-Key)", value=API_KEY, type="password")
        api_base_box = gr.Textbox(label="API Base", value=API_BASE)

    def set_env(key, base):
        global API_KEY, API_BASE
        API_KEY = key
        API_BASE = base.rstrip("/")
        return f"Configured API {API_BASE}"

    gr.Button("Apply").click(set_env, inputs=[api_key_box, api_base_box], outputs=[gr.Textbox(label="Status")])

    gr.Markdown("## Ask")
    q = gr.Textbox(label="Question")
    answer = gr.Textbox(label="Answer", lines=10)
    sources = gr.Textbox(label="Top context", lines=8)
    gr.Button("Run").click(ui_ask, inputs=[q], outputs=[answer, sources])

    gr.Markdown("## Map to MITRE")
    ev = gr.Textbox(label="Evidence / Findings", lines=6)
    table = gr.Dataframe(headers=["Technique ID", "Name", "Tactics", "Snippet"], datatype=["str","str","str","str"])
    gr.Button("Map").click(ui_map, inputs=[ev], outputs=[table])

    gr.Markdown("## Suggest Queries")
    le = gr.Textbox(label="Log excerpt", lines=6)
    siem = gr.Radio(choices=["kql", "spl"], value="kql", label="SIEM")
    qs = gr.Textbox(label="Suggested queries", lines=6)
    gr.Button("Suggest").click(ui_suggest, inputs=[le, siem], outputs=[qs])

if __name__ == "__main__":
    demo.launch(share=SHARE)
