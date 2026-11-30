"""NyayaDoot FastAPI entrypoint — serves API endpoints and built frontend on port 3000."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

_ENV_FILE_MTIMES: dict[Path, int] = {}
_LOADED_ENV_KEYS: set[str] = set()


def _load_local_env(force: bool = False) -> bool:
    """Load root .env and backend/.env for local runs, overriding stale OS keys and refreshing on change."""
    if os.getenv("PYTEST_CURRENT_TEST") and not force:
        return False

    root_dir = Path(__file__).resolve().parents[2]
    env_paths = (root_dir / ".env", root_dir / "backend" / ".env")
    current_mtimes = {
        p: (p.stat().st_mtime_ns if p.exists() else -1)
        for p in env_paths
    }
    if not force and _ENV_FILE_MTIMES == current_mtimes:
        return False

    prev_gemini = os.environ.get("GEMINI_API_KEY", "")
    parsed_values: dict[str, str] = {}
    placeholder_keys: set[str] = set()

    for env_path in env_paths:
        if not env_path.exists():
            continue
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if not key:
                continue
            if val and not val.startswith("your_"):
                parsed_values[key] = val
                placeholder_keys.discard(key)
            else:
                parsed_values.pop(key, None)
                placeholder_keys.add(key)

    for stale_key in list(_LOADED_ENV_KEYS - set(parsed_values)):
        os.environ.pop(stale_key, None)
        _LOADED_ENV_KEYS.discard(stale_key)

    for key, val in parsed_values.items():
        os.environ[key] = val
        _LOADED_ENV_KEYS.add(key)

    if "OPENAI_API_KEY" in placeholder_keys and os.environ.get("OPENAI_API_KEY", "").strip().startswith("sk-or-"):
        os.environ.pop("OPENAI_API_KEY", None)

    _ENV_FILE_MTIMES.clear()
    _ENV_FILE_MTIMES.update(current_mtimes)
    return os.environ.get("GEMINI_API_KEY", "") != prev_gemini


_load_local_env(force=True)

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import extractor
from .extractor import (
    LANGUAGE_PROMPTS,
    _clean_api_key,
    analyze_grievance,
    extract_single_field,
    get_active_providers,
    parse_voice_edit_command,
    run_agent_turn,
    synthesize_speech_bytes,
    transcribe_audio_bytes,
)
from .authorities import AUTHORITIES, get_authorities_for_category, list_authorities
from .kb import DEPARTMENTS, STATUTES
from .pdf_gen import build_petition_pdf
from .taxonomy import CATEGORIES, DOMAINS, TAXONOMY_VERSION

app = FastAPI(title="NyayaDoot API", version="0.4.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEMO_PRESETS = [
    {
        "id": "widow_pension",
        "title": "Widow Pension Delay (Hindi)",
        "language": "hi-IN",
        "text": (
            "Mera naam Kamla Devi hai. Main Ward 14, Patna se bol rahi hoon. "
            "Meri vidhwa pension 5 months se band hai, e-KYC bhi karwaya tha lekin "
            "bank mein paisa nahi aaya. ₹3000 pending hai, please madad karein."
        ),
    },
    {
        "id": "cyber_scam",
        "title": "UPI Fraud / Scam 1930 (English)",
        "language": "en-IN",
        "text": (
            "My name is Rohit Verma from Lucknow. Today at 2:15 PM someone called pretending "
            "to be bank KYC agent, sent a phishing OTP link, and ₹18,500 was stolen from my UPI. "
            "UTR number is 531209871234."
        ),
    },
    {
        "id": "rbi_bank",
        "title": "RBI Bank / UPI Failure (English)",
        "language": "en-IN",
        "text": (
            "My name is Neha Gupta from Pune. ₹12,000 was deducted from my SBI account during a "
            "failed UPI transaction on 10 October 2026, UTR 429817263544. I complained to SBI "
            "on 12 October 2026 and 35 days have passed with no refund."
        ),
    },
    {
        "id": "police_fir",
        "title": "Police Refused FIR (Hindi/Hinglish)",
        "language": "hi-IN",
        "text": (
            "Mera naam Rajesh Yadav hai, Gorakhpur se. 20 November ko meri bike chori hui thi, "
            "lekin Kotwali police station thana ne meri FIR likhne se mana kar diya."
        ),
    },
    {
        "id": "pds_ration",
        "title": "Ration Card / Dealer Issue (Hindi)",
        "language": "hi-IN",
        "text": (
            "Main Sunita Devi, Gaya se bol rahi hoon. Hamara ration dealer kotedar 2 months se "
            "PHH ration card par anaj nahi de raha aur jyada paise maang raha hai."
        ),
    },
    {
        "id": "ambiguous_upi",
        "title": "Ambiguous UPI Deduction (Tests Tap Cards)",
        "language": "en-IN",
        "text": "My money ₹8,000 got deducted through UPI yesterday and nobody is helping me get it back.",
    },
    {
        "id": "mgnrega_wages",
        "title": "MGNREGA Unpaid Wages (Hindi)",
        "language": "hi-IN",
        "text": (
            "Main Ramkhelawan Yadav, Vaishali zile ke Raghopur panchayat se bol raha hoon. "
            "Hamne is mahine 22 din kaam kiya lekin 45 din ho gaye, ek bhi paisa nahi aaya. "
            "Job card number JH-05-003-021-000119 hai aur Gram Pradhan kuch nahi kar raha."
        ),
    },
    {
        "id": "civic_water",
        "title": "Civic Water Leak & Drain Block (Hindi/English)",
        "language": "hi-IN",
        "text": (
            "Mera naam Ramesh Kumar hai, Ward 8, Secunderabad se. Hamari gali mein pichle 3 weeks se "
            "drinking water pipeline leak ho rahi hai aur nali ka ganda paani peene ke paani mein mil raha hai."
        ),
    },
]


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    language: str = Field(default="en-IN")
    complainant_name: str | None = None
    location: str | None = None
    duration: str | None = None
    selected_department_id: str | None = None
    selected_category_id: str | None = None
    selected_authority_id: str | None = None
    field_values: dict[str, str] | None = None
    skipClarify: bool = False
    wispr_flow_mode: bool = Field(
        default=False,
        description=(
            "Set true when the text was dictated via Wispr Flow (already transcribed). "
            "Skips server-side STT and treats req.text as the authoritative transcript."
        ),
    )


class VoiceEditRequest(BaseModel):
    command: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    language: str = Field(default="en-IN")
    selected_department_id: str | None = None
    field_values: dict[str, str] = Field(default_factory=dict)


class ExtractFieldRequest(BaseModel):
    field_key: str = Field(..., min_length=1)
    spoken_answer: str = Field(..., min_length=1)
    field_label: str = ""
    language: str = Field(default="hi-IN")


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1)
    language: str = Field(default="hi-IN")


class PdfRequest(BaseModel):
    pdf_template: str = "generic"
    addressee: str = "The Grievance Redressal Officer"
    department_name: str
    portal: str
    complainant_name: str = "Citizen Applicant"
    location: str = "Not specified"
    duration: str = "Not specified"
    amount: str = "N/A"
    subject: str
    narrative: str
    relief_sought: str | None = None
    escalation_authority: str = "Appellate Authority"
    statutes: list[dict[str, Any]] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    attachments: list[str] = Field(default_factory=list)
    urgent_banner: dict[str, Any] | None = None
    complaint_domain: str | None = None
    complaint_category: str | None = None
    complaint_issue_type: str | None = None
    jurisdiction: dict[str, Any] | None = None
    authority_resolution: dict[str, Any] | None = None
    verification_status: str | None = None
    portal_url: str | None = None
    submission_instructions: list[str] = Field(default_factory=list)
    draft_disclaimer: str | None = None


def _refresh_local_env() -> None:
    """Refresh env keys from .env when modified on disk during local runs."""
    if _load_local_env(force=False):
        extractor._GEMINI_COOLDOWN_UNTIL = 0.0


@app.get("/api/health")
def health() -> dict[str, Any]:
    _refresh_local_env()
    has_key = any(
        bool(_clean_api_key(k))
        for k in ("GROQ_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "SARVAM_API_KEY")
    )
    active = get_active_providers()
    return {
        "status": "ok",
        "app": "NyayaDoot",
        "version": "0.4.0",
        "mode": "cloud-ai-enhanced" if has_key else "local-verified-kb",
        "key_configured": has_key,
        "sarvam_configured": bool(_clean_api_key("SARVAM_API_KEY")),
        "active_llm_provider": active["llm"],
        "active_stt_provider": active["stt"],
        "key_message": (
            f"Cloud AI active ({active['llm']} / {active['stt']})"
            if has_key
            else "Local verified KB mode (zero keys required)"
        ),
        "departments_loaded": len(DEPARTMENTS),
        "statutes_loaded": len(STATUTES),
        "taxonomy_version": TAXONOMY_VERSION,
        "taxonomy_domains_loaded": len(DOMAINS),
        "taxonomy_categories_loaded": len(CATEGORIES),
        "authorities_loaded": len(AUTHORITIES),
        "wispr_flow_compatible": True,
        "wispr_flow_note": (
            "NyayaDoot accepts pre-transcribed text from Wispr Flow dictation via "
            "POST /api/analyze with wispr_flow_mode=true — skips server-side STT "
            "and treats req.text as the final transcript."
        ),
    }


@app.get("/api/languages")
def languages() -> list[dict[str, str]]:
    return [
        {
            "code": code,
            "label": cfg["label"],
            "welcome_voice": cfg["welcome_voice"],
            "confirm_ask": cfg["confirm_ask"],
            "next_step_voice": cfg["next_step_voice"],
        }
        for code, cfg in LANGUAGE_PROMPTS.items()
    ]


@app.get("/api/departments")
def departments() -> list[dict[str, Any]]:
    return DEPARTMENTS


@app.get("/api/taxonomy")
def taxonomy() -> dict[str, Any]:
    return {
        "version": TAXONOMY_VERSION,
        "domains": DOMAINS,
        "categories": CATEGORIES,
    }


@app.get("/api/authorities")
def authorities(category_id: str | None = None) -> list[dict[str, Any]]:
    if category_id:
        return get_authorities_for_category(category_id)
    return list_authorities()


@app.get("/api/presets")
def presets() -> list[dict[str, str]]:
    return DEMO_PRESETS


def _parse_bool_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in {"1", "true", "yes", "on"}


def _parse_json_field(raw: Any, expected_type: type, default: Any) -> Any:
    if isinstance(raw, expected_type):
        return raw
    if raw is None:
        return default
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, expected_type) else default
    except Exception:
        return default


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    _refresh_local_env()
    result = analyze_grievance(
        text=req.text,
        language=req.language,
        complainant_name=req.complainant_name,
        location=req.location,
        duration=req.duration,
        selected_department_id=req.selected_department_id,
        field_values=req.field_values,
        skip_clarify=req.skipClarify,
        selected_category_id=req.selected_category_id,
        selected_authority_id=req.selected_authority_id,
    )
    if req.wispr_flow_mode:
        result["wispr_flow_mode"] = True
        result["stt_source"] = "wispr_flow_dictation"
    return result


@app.post("/api/agent/turn")
async def agent_turn(request: Request) -> dict[str, Any]:
    _refresh_local_env()
    content_type = (request.headers.get("content-type") or "").lower()
    audio_bytes: bytes | None = None
    filename = "turn.webm"
    audio_content_type = "audio/webm"
    text_val: str | None = None
    language = "auto"
    history: list[dict[str, Any]] = []
    known_facts: dict[str, str] = {}
    selected_department_id: str | None = None
    selected_category_id: str | None = None
    selected_authority_id: str | None = None
    force_draft = False
    wispr_flow_mode = False

    if "application/json" in content_type:
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        if isinstance(payload, dict):
            raw_t = payload.get("text")
            text_val = str(raw_t) if raw_t is not None else None
            language = str(payload.get("language") or "auto")
            history = _parse_json_field(payload.get("history"), list, [])
            known_facts = _parse_json_field(payload.get("known_facts"), dict, {})
            sel = payload.get("selected_department_id")
            selected_department_id = str(sel).strip() if sel else None
            sel_cat = payload.get("selected_category_id")
            selected_category_id = str(sel_cat).strip() if sel_cat else None
            sel_auth = payload.get("selected_authority_id")
            selected_authority_id = str(sel_auth).strip() if sel_auth else None
            force_draft = _parse_bool_flag(payload.get("force_draft"))
            wispr_flow_mode = _parse_bool_flag(payload.get("wispr_flow_mode"))
    else:
        form = await request.form()
        raw_audio = form.get("audio")
        if hasattr(raw_audio, "read"):
            audio_bytes = await raw_audio.read()
            filename = getattr(raw_audio, "filename", None) or "turn.webm"
            audio_content_type = getattr(raw_audio, "content_type", None) or "audio/webm"
        raw_t = form.get("text")
        text_val = str(raw_t) if raw_t is not None else None
        language = str(form.get("language") or "auto")
        history = _parse_json_field(form.get("history"), list, [])
        known_facts = _parse_json_field(form.get("known_facts"), dict, {})
        sel = form.get("selected_department_id")
        selected_department_id = str(sel).strip() if sel else None
        sel_cat = form.get("selected_category_id")
        selected_category_id = str(sel_cat).strip() if sel_cat else None
        sel_auth = form.get("selected_authority_id")
        selected_authority_id = str(sel_auth).strip() if sel_auth else None
        force_draft = _parse_bool_flag(form.get("force_draft"))
        wispr_flow_mode = _parse_bool_flag(form.get("wispr_flow_mode"))

    return run_agent_turn(
        text=text_val,
        audio_bytes=audio_bytes,
        filename=filename,
        content_type=audio_content_type,
        language=language,
        history=history,
        known_facts=known_facts,
        selected_department_id=selected_department_id,
        force_draft=force_draft,
        wispr_flow_mode=wispr_flow_mode,
        selected_category_id=selected_category_id,
        selected_authority_id=selected_authority_id,
    )


@app.post("/api/voice-edit")
def voice_edit(req: VoiceEditRequest) -> dict[str, Any]:
    _refresh_local_env()
    parsed = parse_voice_edit_command(
        command=req.command,
        language=req.language,
        current_fields=req.field_values,
    )
    updated_fields = dict(req.field_values)
    if parsed.get("matched") and parsed.get("field") and parsed.get("value"):
        updated_fields[parsed["field"]] = parsed["value"]

    result = analyze_grievance(
        text=req.text,
        language=req.language,
        selected_department_id=req.selected_department_id,
        field_values=updated_fields,
    )
    result["voice_edit"] = {
        "matched": bool(parsed.get("matched")),
        "updated_field": parsed.get("field"),
        "updated_value": parsed.get("value"),
    }
    return result


@app.post("/api/extract-field")
def extract_field(req: ExtractFieldRequest) -> dict[str, Any]:
    _refresh_local_env()
    return extract_single_field(
        field_key=req.field_key,
        spoken_answer=req.spoken_answer,
        field_label=req.field_label,
        language=req.language,
    )


@app.post("/api/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    language: str = Form("hi-IN"),
) -> dict[str, Any]:
    _refresh_local_env()
    audio_bytes = await audio.read()
    return transcribe_audio_bytes(
        audio_bytes=audio_bytes,
        filename=audio.filename or "recording.webm",
        content_type=audio.content_type or "audio/webm",
        language=language,
    )


@app.post("/api/tts")
def tts(req: TtsRequest) -> Response:
    _refresh_local_env()
    result = synthesize_speech_bytes(text=req.text, language=req.language)
    if result is None:
        return JSONResponse(
            content={"available": False, "message": "Using browser speechSynthesis fallback"},
            status_code=200,
        )
    audio_bytes, media_type = result
    return Response(content=audio_bytes, media_type=media_type)


@app.post("/api/generate-pdf")
def generate_pdf(req: PdfRequest) -> Response:
    pdf_bytes = build_petition_pdf(req.model_dump())
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="NyayaDoot_Petition.pdf"'},
    )


STATIC_DIR = Path(__file__).resolve().parents[2] / "static"
if STATIC_DIR.exists():
    assets_dir = STATIC_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = STATIC_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(STATIC_DIR / "index.html")
