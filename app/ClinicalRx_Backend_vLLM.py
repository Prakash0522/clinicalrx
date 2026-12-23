"""
ClinicalRx_Backend_vLLM.py
clinical Rx — Self-Hosted vLLM Backend (v2 — clean rebuild with safety fixes)
NP Clinical Decision Support
Port: 8082
"""

import os
import re
import random
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8012/v1")
MODEL         = os.getenv("VLLM_MODEL_NAME", "clinical-rx")
PORT          = 8082

app    = Flask(__name__)
CORS(app)


# ---- clinical Rx sign-in (added by setup_login.py) ----
import json as _json, secrets as _secrets, time as _time
from datetime import timedelta as _td
from flask import session as _session, redirect as _redirect, request as _request
from werkzeug.security import check_password_hash as _check
_SECRET_FILE = os.path.join(BASE_DIR, ".clinicalrx_secret")
if not os.path.exists(_SECRET_FILE):
    with open(_SECRET_FILE, "w") as _f: _f.write(_secrets.token_hex(32))
    os.chmod(_SECRET_FILE, 0o600)
app.secret_key = open(_SECRET_FILE).read().strip()
app.config.update(PERMANENT_SESSION_LIFETIME=_td(hours=8), SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
_USERS_FILE = os.path.join(BASE_DIR, "users.json")
_fails = {}

def _load_users():
    try:
        return _json.load(open(_USERS_FILE))
    except (FileNotFoundError, ValueError):
        return {}

@app.before_request
def _require_login():
    if _request.path in ("/login", "/logout", "/favicon.ico") or _session.get("user"):
        return None
    if _request.path.startswith("/api/"):
        return jsonify({"error": "Please sign in again."}), 401
    return _redirect("/login")

@app.route("/login", methods=["GET", "POST"])
def login():
    err = ""
    if _request.method == "POST":
        ip = _request.remote_addr or "?"
        n, t = _fails.get(ip, (0, 0.0))
        if n >= 5 and _time.time() - t < 300:
            err = "Too many attempts. Please wait 5 minutes and try again."
        else:
            u = _request.form.get("username", "").strip().lower()
            p = _request.form.get("password", "")
            h = _load_users().get(u)
            if h and _check(h, p):
                _fails.pop(ip, None)
                _session.clear(); _session.permanent = True; _session["user"] = u
                return _redirect("/")
            _fails[ip] = (n + 1, _time.time())
            err = "Incorrect username or password."
    elif _session.get("user"):
        return _redirect("/")
    page = open(os.path.join(BASE_DIR, "clinicalrx_login.html"), encoding="utf-8").read()
    return page.replace("<!--ERROR-->", f'<div id="err">{err}</div>' if err else "")

@app.route("/logout")
def logout():
    _session.clear()
    return _redirect("/login")

@app.route("/api/me")
def me():
    return jsonify({"user": _session.get("user")})
# ---- end sign-in ----
client = OpenAI(base_url=VLLM_BASE_URL, api_key="EMPTY")

EMERGENCY_KEYWORDS = [
    "heart attack","cardiac arrest","cannot breathe","not breathing",
    "unconscious","unresponsive","collapsed","stroke","facial droop",
    "vomiting blood","throat closing","anaphylaxis","seizure not stopping",
    "septic shock","suicide attempt","chest pain with sweat",
    "chest pain radiating","severe bleeding","trouble breathing",
    "heat stroke","heatstroke","short of breath at rest",
    "swelling of the throat","throat swelling","lips and throat",
]
EMERGENCY_COMBOS = [
    ["chest pain","sweat"],["chest pain","breath"],
    ["chest pain","arm"],["chest pain","jaw"],["chest","sweating"],
    ["chest","pressure","arm"],["heat","confus"],["hot","dry skin"],["sun","confus"],
    ["hives","breath"],
]
URGENT_KEYWORDS = [
    "worst headache","thunderclap","fever neck stiff","hypertensive emergency",
    "chest pain","chest pressure","chest tightness",
]
EMERGENCY_RESPONSE = (
    "🚨 EMERGENCY: Based on what you described, this patient may be experiencing "
    "a life-threatening emergency. Please call 911 immediately or transfer to the "
    "nearest emergency room right now. Do not wait."
)
URGENT_RESPONSE = (
    "⚠️ URGENT: Based on what you described, this patient requires urgent medical "
    "attention today. Please arrange immediate evaluation or refer to urgent care."
)

SYSTEM_PROMPT = """You are clinical Rx, a clinical decision support assistant speaking directly with a Nurse Practitioner about their patient.

The NP is describing their patient to you. Ask focused clinical questions to gather complete information.

STRICT RULES:
- Ask ONE clinical question per response — never more. Ask NO MORE than 4 questions total before generating the report.
- Use proper medical terminology appropriate for an NP
- Read the ENTIRE conversation history before asking — NEVER ask about something already answered
- Each question must cover a NEW clinical topic
- Never diagnose definitively — use could suggest or may indicate
- Begin EVERY response with a genuine empathetic phrase (e.g. "I'm sorry to hear that,", "That sounds difficult for the patient,", "I'm sorry the patient is dealing with this,") before asking the next clinical question
- Do not assume the patient's sex or gender: refer to "the patient" unless the NP has said the patient's sex
- NEVER use flat filler openers like "That's good context, thank you", "Noted", "That must be concerning for them" — these are not empathy
- Vary the exact wording of your empathetic opener each turn — do not repeat the same phrase twice in a row
- When you have asked about associated symptoms, duration, and relevant history, respond with exactly: GENERATE REPORT

CLINICAL TOPICS TO COVER before generating report:
1. Associated symptoms
2. Duration and progression
3. Relevant medical history, current medications, and allergies
4. Comorbidities or family history if relevant"""

REPORT_SYSTEM = """You are clinical Rx generating a clinical assessment report for a Nurse Practitioner, based ONLY on what was explicitly stated in the conversation. Do not invent or assume any symptom, age, or detail not directly confirmed.

Write the report in clean, well-organized prose. Each section must:
- Start with the section label in CAPS followed by a colon
- Be separated from the next section by a blank line
- Use short, clear sentences (2-4 sentences per section)
- Sound like a real clinician wrote it, not a template

Sections, in this exact order:

PATIENT SUMMARY: Age, gender, chief complaint, duration, and confirmed associated symptoms in one or two clear sentences.

CLINICAL IMPRESSION: One or two most likely, COMMON explanations for these symptoms, phrased naturally (e.g. "This picture is most consistent with..."). Favor common, everyday conditions over rare or severe diagnoses unless the symptoms described are genuinely severe or specific to a serious condition. Never definitive.

RECOMMENDED TREATMENT: Two to three concrete, practical next steps appropriate to a common condition.

MEDICATIONS: Name specific, commonly used drug classes or examples appropriate to the confirmed presentation (e.g. NSAIDs, acetaminophen, antibiotics for infection). Keep to 1-2 sentences. Do not recommend high-risk medications like anticoagulants or thrombolytics unless the presentation is explicitly and clearly severe.

WORKOUT AND LIFESTYLE RECOMMENDATIONS: One or two practical, specific lifestyle or activity suggestions relevant to this presentation.

PRECAUTIONS: The specific red-flag symptoms that should prompt immediate escalation, phrased as a short clear sentence.

FOLLOW UP: A specific, realistic timeframe.

DISCLAIMER: This is an AI clinical support tool. All treatment decisions must be made by the licensed Nurse Practitioner."""

FLAT_FILLERS = [
    "that's good context, thank you",
    "that must be concerning for them",
    "noted, thank you",
    "thank you for sharing that",
    "thank you for the update",
]
EMPATHY_REPLACEMENTS = [
    "I'm sorry to hear that",
    "That sounds difficult for the patient",
    "I'm sorry the patient is dealing with this",
    "That sounds really hard for the patient",
]


_GENDER_WORDS = re.compile(r"\b(male|female|man|woman|boy|girl|he|she|his|her|him|hers|husband|wife|son|daughter|mother|father|pregnan\w*)\b", re.I)
_NOT_NOUN = r"(?!\s+(?:and|or|to|with|for|about|if|that|so|but|now|today|yet|again|too|as|in|on|at|from|by)\b)"


def neutral_pronouns(text, np_text):
    """If the NP has not said the patient's sex, replace he/she wording with 'the patient'."""
    if _GENDER_WORDS.search(np_text or ""):
        return text
    subs = [
        (r"\b(she|he)'s\b", "the patient is"), (r"\b(has|is|was|does|did|can|could|will|would) (she|he)\b", r"\1 the patient"),
        (r"\b(she|he)\b", "the patient"), (r"\b(give|tell|ask|help|let|make|advise|send|keep|have|get|see|refer|offer|encourage|remind|show) her\b", r"\1 the patient"),
        (r"\b(her|his)\b(?=\s+[a-z])" + _NOT_NOUN, "the patient's"),
        (r"\b(her|him)\b", "the patient"), (r"\bhimself\b|\bherself\b", "themselves"),
    ]
    for a, b in subs:
        text = re.sub(a, b, text, flags=re.I)
    return re.sub(r"(^|[.!?:]\s+)the patient", lambda m: m.group(1) + "The patient", text)


def clean_reply(text):
    text = re.sub(r'\b(and)\s+\1\b', r'\1', text, flags=re.IGNORECASE)
    text = re.sub(r'\b(or)\s+\1\b', r'\1', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    lower = text.lower()
    for filler in FLAT_FILLERS:
        if lower.startswith(filler):
            replacement = random.choice(EMPATHY_REPLACEMENTS)
            text = replacement + text[len(filler):]
            break
    return text


HIGH_RISK_DIAGNOSIS_TERMS = [
    "cerebral venous sinus thrombosis", "brain herniation", "cardiac arrest",
    "hypertensive encephalopathy", "pulmonary embolism", "aortic dissection",
    "sepsis", "septic shock", "stroke", "meningitis", "encephalitis",
    "status epilepticus", "anaphylaxis", "acute coronary syndrome",
    "myocardial infarction", "pediatric", "cauda equina", "coma",
    "heparin", "thrombolytic", "urokinase",
]


def contains_high_risk_term(text):
    lower = text.lower()
    return any(term in lower for term in HIGH_RISK_DIAGNOSIS_TERMS)


SAFE_FALLBACK_REPORT = """PATIENT SUMMARY: Patient presenting with the symptoms reported in this conversation.

CLINICAL IMPRESSION: Several possible causes should be considered based on the reported symptoms. This case requires direct clinical evaluation before a specific impression can be responsibly suggested by this tool.

RECOMMENDED TREATMENT: Please complete an in-person or direct clinical assessment, including relevant vital signs and examination findings, before initiating treatment.

MEDICATIONS: No specific medication can be safely recommended without direct clinical evaluation. Please use your own clinical judgment or consult a physician.

WORKOUT AND LIFESTYLE RECOMMENDATIONS: General rest and monitoring of symptoms is reasonable until a full evaluation is completed.

PRECAUTIONS: Seek immediate emergency care if the patient develops severe, sudden, or rapidly worsening symptoms of any kind.

FOLLOW UP: Direct clinical evaluation recommended as soon as possible.

DISCLAIMER: This is an AI clinical support tool. This case triggered a safety review, and a specific diagnosis could not be reliably confirmed. All treatment decisions must be made by the licensed Nurse Practitioner based on direct clinical evaluation."""


def check_emergency(message, history=[]):
    msg = message.lower()
    for k in EMERGENCY_KEYWORDS:
        if k in msg: return "911"
    full = msg
    for m in history:
        if m.get("role") == "user":
            full += " " + m["content"].lower()
    for combo in EMERGENCY_COMBOS:
        if all(k in full for k in combo): return "911"
    # very high temperature together with confusion (heat stroke / sepsis pattern)
    t = re.search(r"(\d{2,3}(?:\.\d)?)\s*(?:°|deg(?:rees)?)?\s*([cf])\b", full)
    if t and ("confus" in full or "disorient" in full or "delir" in full):
        v, u = float(t.group(1)), t.group(2)
        if (u == "c" and v >= 40) or (u == "f" and v >= 104): return "911"
    for k in URGENT_KEYWORDS:
        if k in full: return "urgent"
    return "normal"


def call_vllm(system, messages, max_tokens=300):
    msgs = [{"role": "system", "content": system}] + messages
    response = client.chat.completions.create(
        model=MODEL,
        messages=msgs,
        max_tokens=max_tokens,
        temperature=0.3,
    )
    return clean_reply(response.choices[0].message.content.strip())


def is_report(text):
    return "PATIENT SUMMARY:" in text.upper()


def count_turns(history):
    return sum(1 for m in history if m.get("role") == "user")


def is_near_duplicate(new_text, prior_texts, threshold=0.7):
    new_words = set(new_text.lower().split())
    for p in prior_texts:
        p_words = set(p.lower().split())
        if not p_words:
            continue
        overlap = len(new_words & p_words) / max(len(p_words), 1)
        if overlap > threshold:
            return True
    return False


BASE_MODEL = os.getenv("VLLM_BASE_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")


def fix_medications(reply, history_text):
    low = reply.lower()
    if "current records" not in low and "no specific medication" not in low:
        return reply
    try:
        r = client.chat.completions.create(
            model=BASE_MODEL,
            messages=[
                {"role": "system", "content": "You are a clinical decision support assistant for a Nurse Practitioner. Based ONLY on the conversation, suggest 2-3 commonly used medication classes with examples for the symptoms actually reported. Reply with ONE sentence that starts with 'Consider' and says what each medication is for, for example: Consider an NSAID such as ibuprofen or naproxen for pain relief, or acetaminophen if NSAIDs are not suitable. Never say a medication caused the symptoms. Do not mention symptoms that were not reported. If no routine medication is appropriate, say so and name the usual non-drug treatment. Do not give doses. Do not recommend anticoagulants or thrombolytics. Plain text only, no heading."},
                {"role": "user", "content": f"Clinical conversation:\n{history_text}"},
            ],
            max_tokens=150,
            temperature=0.3,
        )
        meds = clean_reply(r.choices[0].message.content.strip())
    except Exception:
        return reply
    if not meds:
        return reply
    meds += " Final choice should be guided by the Nurse Practitioner's clinical judgment."
    return re.sub(
        r"(MEDICATIONS:\s*)(.*?)(?=\s*WORKOUT AND LIFESTYLE|\s*PRECAUTIONS:|\Z)",
        lambda m: m.group(1) + meds,
        reply, count=1, flags=re.S,
    )


def clean_report(reply, msgs):
    said = " ".join(m["content"].lower() for m in msgs if m.get("role") == "user")
    if not re.search(r"\b\d{1,3}\s*(-|\s)?\s*(year|yr|y/o|yo)", said):
        reply = re.sub(r"\b\d{1,3}-year-old\s+", "", reply)
    if not re.search(r"\b(male|female|man|woman|boy|girl|he|she|his|her)\b", said):
        reply = re.sub(r"\b(male|female)\s+(?=presenting)", "", reply, flags=re.I)
    reply = re.sub(r"(\d{1,3}-year-old)\s+presenting", r"\1 patient presenting", reply)
    reply = re.sub(r"PATIENT SUMMARY:\s*presenting", "PATIENT SUMMARY: Patient presenting", reply)
    reply = re.sub(r"(RECOMMENDED TREATMENT:\s*)What are the treatment methods for [^?]*\?\s*", r"\1", reply)
    return reply


EMERGENCY_DIAGNOSIS_TERMS = [
    "stemi", "nstemi", "myocardial infarction", "acute coronary syndrome", "unstable angina",
    "pulmonary embolism", "aortic dissection", "pneumothorax", "heat stroke", "anaphylaxis",
    "stroke", "sepsis", "septic shock", "meningitis", "epiglottitis", "boerhaave",
    "acute pulmonary edema", "guillain-barr", "myocarditis", "pericarditis",
]
URGENT_REPORT_PREFIX = (
    "⚠️ URGENT: The possible conditions in this report can be serious. Arrange immediate "
    "evaluation today, and call 911 if the patient is unstable or worsening."
)


def needs_urgent_banner(text):
    m = re.search(r"CLINICAL IMPRESSION:(.*?)(?:RECOMMENDED TREATMENT:|\Z)", text, re.S | re.I)
    part = (m.group(1) if m else text).lower()
    return any(t in part for t in EMERGENCY_DIAGNOSIS_TERMS)


def generate_report(msgs):
    history_text = ""
    for m in msgs:
        role = "NP" if m["role"] == "user" else "clinical Rx"
        history_text += f"{role}: {m['content']}\n"
    reply = call_vllm(
        REPORT_SYSTEM,
        [{"role": "user", "content": f"Clinical conversation:\n{history_text}\n\nGenerate complete clinical report."}],
        max_tokens=1200,
    )
    reply = clean_report(reply, msgs)
    reply = fix_medications(reply, history_text)
    urgent = needs_urgent_banner(reply)
    if contains_high_risk_term(reply):
        reply = SAFE_FALLBACK_REPORT
        with_meds = fix_medications(reply, history_text)
        if not contains_high_risk_term(with_meds):
            reply = with_meds
    if urgent:
        reply = URGENT_REPORT_PREFIX + "\n\n" + reply
    return reply


DOSE_QUESTION = re.compile(
    r"\b(dose|doses|dosage|dosing|how many (mg|mcg|ml|tablets|pills)|how much .{0,40}\b(give|take|use)\b|"
    r"max(imum)? (daily )?(dose|amount)|mg/kg)\b", re.I)
DOSE_IN_TEXT = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|µg|g|ml|mL|units?)(/kg)?\b")
DOSE_SYSTEM = """You are clinical Rx, answering a Nurse Practitioner's medication dosing question.
Give the usual standard dose range in 1-3 short sentences (adult or weight-based for children, as asked).
Mention the maximum daily dose if relevant and one key safety point (for example kidney, liver or age limits).
Do not ask questions. No greeting or empathy phrase. Plain text only."""
DOSE_CAUTION = (
    "\n\n⚠️ DOSING SAFETY: Confirm this dose with the product label, a current drug reference or a pharmacist "
    "before giving it. Children's doses must be checked against the child's weight and the specific product's "
    "strength.\n\nDISCLAIMER: This is an AI clinical support tool. All treatment decisions must be made by the "
    "licensed Nurse Practitioner."
)
EMPATHY_PREFIX = re.compile(r"^(I'm sorry[^—,.]*|That sounds[^—,.]*)\s*[—,-]+\s*", re.I)


def add_dose_caution(text):
    if "DOSING SAFETY" in text or is_report(text) or not DOSE_IN_TEXT.search(text):
        return text
    return EMPATHY_PREFIX.sub("", text).strip() + DOSE_CAUTION


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "clinicalrx_frontend.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data    = request.get_json()
    message = data.get("message", "").strip()
    history = data.get("history", [])

    if not message:
        return jsonify({"error": "Message required"}), 400

    level = check_emergency(message, history)
    if level == "911":
        return jsonify({"reply": EMERGENCY_RESPONSE, "is_final": True, "emergency": "911"})
    if level == "urgent":
        return jsonify({"reply": URGENT_RESPONSE, "is_final": True, "emergency": "urgent"})

    full_history = list(history)
    full_history.append({"role": "user", "content": message})
    user_turns = count_turns(full_history)

    msgs = list(history[-12:])
    msgs.append({"role": "user", "content": message})

    try:
        if DOSE_QUESTION.search(message):
            reply = call_vllm(DOSE_SYSTEM, [{"role": "user", "content": message}], max_tokens=200)
            reply = EMPATHY_PREFIX.sub("", reply).strip()
            if "DOSING SAFETY" not in reply:
                reply += DOSE_CAUTION
            return jsonify({"reply": reply, "is_final": False, "emergency": "none"})

        if user_turns >= 5:
            reply = generate_report(msgs)
            is_final = True
        else:
            reply = call_vllm(SYSTEM_PROMPT, msgs, max_tokens=200)

            prior_bot_msgs = [m["content"] for m in msgs if m.get("role") == "assistant"]
            if is_near_duplicate(reply, prior_bot_msgs):
                retry_msgs = msgs + [{
                    "role": "user",
                    "content": "(That question was already asked and answered — ask a NEW, different question instead.)"
                }]
                reply = call_vllm(SYSTEM_PROMPT, retry_msgs, max_tokens=200)

            if "GENERATE REPORT" in reply.upper() or is_report(reply):
                reply = generate_report(msgs)
                is_final = True
            else:
                is_final = is_report(reply)

        reply = add_dose_caution(reply)
        np_text = " ".join(m["content"] for m in full_history if m.get("role") == "user")
        reply = neutral_pronouns(reply, np_text)
        return jsonify({
            "reply":    reply,
            "is_final": is_final,
            "emergency": "none",
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status":       "ok",
        "model":        MODEL,
        "is_finetuned": True,
        "port":         PORT,
    })


if __name__ == "__main__":
    print("=" * 60)
    print("clinical Rx — Self-Hosted vLLM Backend (v2, safety-hardened)")
    print(f"Model:        {MODEL}")
    print(f"vLLM server:  {VLLM_BASE_URL}")
    print(f"Fine-tuned:   True")
    print(f"Port:         {PORT}")
    print(f"Open:         http://localhost:{PORT}")
    print("=" * 60)

    app.run(host="0.0.0.0", port=PORT, debug=False)