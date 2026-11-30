"""API endpoint and multi-turn conversational agent tests for NyayaDoot."""

from __future__ import annotations

import io
import json
import os
from typing import Any

import pytest

from backend.app import extractor


def test_health_and_metadata_zero_key(client: Any) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok"
    assert data["mode"] == "local-verified-kb"
    assert data["key_configured"] is False
    assert data["departments_loaded"] == 12
    assert data["statutes_loaded"] == 11

    langs = client.get("/api/languages")
    assert langs.status_code == 200
    assert len(langs.json()) >= 12

    presets = client.get("/api/presets")
    assert presets.status_code == 200
    assert len(presets.json()) >= 6

    depts = client.get("/api/departments")
    assert depts.status_code == 200
    dept_list = depts.json()
    assert len(dept_list) == 12
    for dept in dept_list:
        assert isinstance(dept.get("helpline"), dict)
        assert dept["helpline"].get("number")
        assert dept["helpline"].get("label")


@pytest.mark.parametrize(
    ("expected_dept", "sample_text"),
    [
        ("dept_social_welfare", "Meri vidhwa pension 5 months se band hai Ward 14 Patna se."),
        ("dept_municipal_water", "Our street drinking water pipeline is leaking and drain sewer is blocked."),
        ("dept_electricity", "Hamara bijli meter aur transformer jal gaya hai DISCOM bill bhi galat hai."),
        ("dept_consumer", "Amazon delivered a defective product and company refused warranty refund."),
        ("dept_rti_general", "I want to file an RTI right to information application to the PIO for official record."),
        ("dept_rbi_banking", "Failed UPI transaction at SBI UTR 429817263544 and 35 days passed without RBI Ombudsman resolution."),
        ("dept_cyber_crime", "Fake KYC agent called me, sent phishing OTP link and stole ₹18,500 cyber fraud scam 1930."),
        ("dept_pds_ration", "Hamara ration card dealer kotedar 2 months se anaj nahi de raha NFSA PHH."),
        ("dept_mgnrega_labour", "MGNREGA job card unpaid wages for 22 days work under Gram Panchayat."),
        ("dept_police_fir", "Kotwali police station thana SHO refused to register my FIR under BNSS 173."),
        ("dept_health_pmjay", "Empanelled hospital denied cashless Ayushman Bharat PM-JAY treatment and overcharged me."),
        ("dept_edistrict_rtps", "My caste certificate application under State RTPS e-District is pending past 45 days."),
    ],
)
def test_analyze_classifies_all_12_departments(client: Any, expected_dept: str, sample_text: str) -> None:
    res = client.post(
        "/api/analyze",
        json={"text": sample_text, "language": "auto"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["needs_retry"] is False
    assert body["department"]["id"] == expected_dept
    assert body["portal_kit"]["helpline"]["number"] == body["department"]["helpline"]["number"]
    assert body["detected_language"]
    assert body["spoken_summary_en"]


def test_analyze_age_clarification_skip_and_disambiguation(client: Any) -> None:
    amb = client.post(
        "/api/analyze",
        json={
            "text": "My money ₹8,000 got deducted through UPI yesterday and nobody is helping.",
            "language": "auto",
        },
    )
    assert amb.status_code == 200
    amb_data = amb.json()
    assert amb_data["needs_disambiguation"] is True
    assert len(amb_data["candidate_departments"]) >= 2

    res = client.post(
        "/api/analyze",
        json={
            "text": "Mera naam Kamla Devi hai, age 54 years, Ward 14 Patna. Widow pension 5 months se band hai.",
            "language": "auto",
            "field_values": {"age": "54", "pension_id": "NSAP-BR-8821"},
            "skipClarify": True,
            "wispr_flow_mode": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["clarifying_questions"] == []
    assert data["extracted_facts"]["age"] == "54"
    assert "aged 54 years" in data["formal_complaint"]["statement_of_facts"]
    assert "NSAP-BR-8821" in data["formal_complaint"]["statement_of_facts"]
    assert data["wispr_flow_mode"] is True
    assert data["stt_source"] == "wispr_flow_dictation"


def test_extract_field_and_voice_edit_including_age(client: Any) -> None:
    ext = client.post(
        "/api/extract-field",
        json={"field_key": "age", "spoken_answer": "मेरी उम्र 62 साल है", "language": "hi-IN"},
    )
    assert ext.status_code == 200
    assert ext.json()["value"] == "62"

    edit_res = client.post(
        "/api/voice-edit",
        json={
            "command": "Change age to 58",
            "text": "Mera naam Kamla Devi hai, Ward 14 Patna, widow pension 5 months se band hai.",
            "language": "hi-IN",
            "field_values": {"complainant_name": "Kamla Devi", "age": "54"},
        },
    )
    assert edit_res.status_code == 200
    payload = edit_res.json()
    assert payload["voice_edit"] == {"matched": True, "updated_field": "age", "updated_value": "58"}
    assert payload["extracted_facts"]["age"] == "58"


def test_agent_turn_multiturn_tenglish_slot_filling_and_force_draft(client: Any) -> None:
    # Turn 1: Code-mixed Tenglish triggers auto te-IN + asks first missing field (complainant_name)
    t1 = client.post(
        "/api/agent/turn",
        json={"text": "Naaku water supply problem undi.", "language": "auto", "history": [], "known_facts": {}},
    )
    assert t1.status_code == 200
    d1 = t1.json()
    assert d1["detected_language"] == "te-IN"
    assert "Telugu" in d1["detected_language_label"]
    assert d1["department"]["id"] == "dept_municipal_water"
    assert d1["department"]["helpline"]["number"] == "155304"
    assert d1["ready_to_draft"] is False
    assert d1["reply_local"]
    assert d1["reply_en"]

    history = [
        {"role": "user", "text_local": "Naaku water supply problem undi."},
        {"role": "agent", "text_local": d1["reply_local"], "text_en": d1["reply_en"]},
    ]

    # Turn 2: Short name reply preserves Telugu language + extracts complainant_name
    t2 = client.post(
        "/api/agent/turn",
        json={
            "text": "Ramesh Kumar",
            "language": "auto",
            "history": history,
            "known_facts": d1["known_facts"],
            "selected_department_id": d1["department"]["id"],
        },
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["detected_language"] == "te-IN"
    assert d2["known_facts"]["complainant_name"] == "Ramesh Kumar"
    assert any(item["key"] == "complainant_name" for item in d2["newly_extracted"])
    assert d2["ready_to_draft"] is False

    history.extend(
        [
            {"role": "user", "text_local": "Ramesh Kumar"},
            {"role": "agent", "text_local": d2["reply_local"], "text_en": d2["reply_en"]},
        ]
    )

    # Turn 3: Multipart form upload with force_draft=true finishes drafting immediately
    t3 = client.post(
        "/api/agent/turn",
        data={
            "text": "Age 48, Ward 8 Secunderabad, 3 weeks",
            "language": "te-IN",
            "history": json.dumps(history),
            "known_facts": json.dumps(d2["known_facts"]),
            "selected_department_id": d2["department"]["id"],
            "force_draft": "true",
        },
    )
    assert t3.status_code == 200
    d3 = t3.json()
    assert d3["ready_to_draft"] is True
    assert d3["known_facts"]["age"] == "48"
    assert d3["spoken_summary"]
    assert d3["spoken_summary_en"]
    assert d3["formal_complaint"]["statement_of_facts"]
    assert d3["portal_kit"]["helpline"]["number"] == "155304"
    assert len(d3["verified_statutes"]) >= 1


def test_agent_turn_empty_audio_zero_key_graceful_and_tts_fallback(client: Any) -> None:
    empty_audio = client.post(
        "/api/agent/turn",
        data={"language": "auto", "history": "[]", "known_facts": "{}"},
        files={"audio": ("turn.webm", io.BytesIO(b"tiny"), "audio/webm")},
    )
    assert empty_audio.status_code == 200
    assert empty_audio.json()["needs_retry"] is True
    assert empty_audio.json()["ready_to_draft"] is False

    tts_res = client.post("/api/tts", json={"text": "నమస్కారం", "language": "te-IN"})
    assert tts_res.status_code == 200
    assert tts_res.json()["available"] is False


def test_agent_turn_gemini_multimodal_audio_single_call(
    client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    fake_gemini_payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "detected_language": "te-IN",
                                    "user_transcript_local": "మా వీధిలో తాగునీరు రావడం లేదు",
                                    "user_transcript_en": "Drinking water is not coming in our street",
                                    "department_id": "dept_municipal_water",
                                    "confidence": 0.92,
                                    "needs_disambiguation": False,
                                    "alternate_department_ids": [],
                                    "extracted_fields": {"duration": "2 weeks"},
                                    "reply_local": "మీ సమస్య అర్థమైంది. మీ పూర్తి పేరు చెప్పగలరా?",
                                    "reply_en": "I understand your water issue. Could you share your full name?",
                                    "ready_to_draft": False,
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    monkeypatch.setattr(
        extractor.urllib.request,
        "urlopen",
        lambda req, timeout=18: _FakeResp(fake_gemini_payload),
    )

    audio_bytes = b"RIFF" + (b"\x00" * 600)
    res = client.post(
        "/api/agent/turn",
        data={"language": "auto", "history": "[]", "known_facts": "{}"},
        files={"audio": ("voice.webm", io.BytesIO(audio_bytes), "audio/webm")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["analysis_engine"] == "gemini-multimodal"
    assert data["detected_language"] == "te-IN"
    assert data["user_transcript_local"] == "మా వీధిలో తాగునీరు రావడం లేదు"
    assert data["department"]["id"] == "dept_municipal_water"
    assert any(x["key"] == "duration" for x in data["newly_extracted"])


def test_agent_turn_sarvam_audio_lid_llm_and_tts(
    client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "fake-sarvam-key")
    # Even when GEMINI_API_KEY is also present, Sarvam handles STT + smart LLM by default
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")

    health = client.get("/api/health").json()
    assert health["sarvam_configured"] is True
    assert health["active_llm_provider"] == "sarvam"
    assert health["active_stt_provider"] == "sarvam"

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    called_urls: list[str] = []

    def _fake_urlopen(req: Any, timeout: int = 15) -> _FakeResp:
        url = req.full_url
        called_urls.append(url)
        assert req.get_header("Api-subscription-key") == "fake-sarvam-key"
        if url.endswith("/speech-to-text"):
            body_bytes = req.data or b""
            assert b"saaras:v4" in body_bytes
            assert b"unknown" in body_bytes
            return _FakeResp(
                {
                    "transcript": "எங்கள் தெருவில் குடிநீர் வரவில்லை 2 weeks ஆகிறது",
                    "language_code": "ta-IN",
                    "language_probability": 0.97,
                }
            )
        if url.endswith("/v1/chat/completions"):
            payload = json.loads((req.data or b"{}").decode("utf-8"))
            assert payload["model"] == "sarvam-105b"
            return _FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "<think>Detecting Tamil water grievance</think>\n"
                                + json.dumps(
                                    {
                                        "detected_language": "ta-IN",
                                        "user_transcript_local": "எங்கள் தெருவில் குடிநீர் வரவில்லை 2 weeks ஆகிறது",
                                        "user_transcript_en": "Drinking water has not come to our street for 2 weeks",
                                        "department_id": "dept_municipal_water",
                                        "confidence": 0.95,
                                        "needs_disambiguation": False,
                                        "alternate_department_ids": [],
                                        "extracted_fields": {"duration": "2 weeks"},
                                        "reply_local": "உங்கள் குடிநீர் பிரச்சனை புரிகிறது. உங்கள் முழுப் பெயர் என்ன?",
                                        "reply_en": "I understand your drinking water issue. What is your full name?",
                                        "ready_to_draft": False,
                                    }
                                )
                            }
                        }
                    ]
                }
            )
        if url.endswith("/text-to-speech"):
            payload = json.loads((req.data or b"{}").decode("utf-8"))
            assert payload["target_language_code"] == "ta-IN"
            assert payload["model"] == "bulbul:v4-flash"
            return _FakeResp({"audios": ["UklGRiQAAABXQVZF"]})
        raise AssertionError(f"Unexpected URL called: {url}")

    monkeypatch.setattr(extractor.urllib.request, "urlopen", _fake_urlopen)

    audio_bytes = b"RIFF" + (b"\x00" * 600)
    res = client.post(
        "/api/agent/turn",
        data={"language": "auto", "history": "[]", "known_facts": "{}"},
        files={"audio": ("voice.webm", io.BytesIO(audio_bytes), "audio/webm")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["analysis_engine"] == "sarvam"
    assert data["stt_engine"] == "sarvam"
    assert data["detected_language"] == "ta-IN"
    assert data["department"]["id"] == "dept_municipal_water"
    assert any(x["key"] == "duration" for x in data["newly_extracted"])
    assert "பெயர்" in data["reply_local"]
    assert any(u.endswith("/speech-to-text") for u in called_urls)
    assert any(u.endswith("/v1/chat/completions") for u in called_urls)

    tts_res = client.post("/api/tts", json={"text": data["reply_local"], "language": "ta-IN"})
    assert tts_res.status_code == 200
    assert tts_res.headers["content-type"] == "audio/wav"
    assert tts_res.content.startswith(b"RIFF")


def test_agent_turn_sarvam_text_lid_recognizes_language_and_replies_smartly(
    client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "fake-sarvam-key")

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    seen_endpoints: list[str] = []

    def _fake_urlopen(req: Any, timeout: int = 15) -> _FakeResp:
        url = req.full_url
        seen_endpoints.append(url)
        if url.endswith("/text-lid"):
            return _FakeResp({"request_id": "req-1", "language_code": "mr-IN", "script_code": "Latn"})
        if url.endswith("/v1/chat/completions"):
            return _FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "detected_language": "mr-IN",
                                        "user_transcript_local": "Majhi vidhwa pension 4 mahine pasun band aahe",
                                        "user_transcript_en": "My widow pension has been stopped for 4 months",
                                        "department_id": "dept_social_welfare",
                                        "confidence": 0.93,
                                        "needs_disambiguation": False,
                                        "alternate_department_ids": [],
                                        "extracted_fields": {"duration": "4 months"},
                                        "reply_local": "तुमची पेन्शन अडचण मला समजली आहे. तुमचे पूर्ण नाव सांगाल का?",
                                        "reply_en": "I understand your pension issue. Could you share your full name?",
                                        "ready_to_draft": False,
                                    }
                                )
                            }
                        }
                    ]
                }
            )
        raise AssertionError(f"Unexpected URL called: {url}")

    monkeypatch.setattr(extractor.urllib.request, "urlopen", _fake_urlopen)

    res = client.post(
        "/api/agent/turn",
        json={
            "text": "Majhi vidhwa pension 4 mahine pasun band aahe",
            "language": "auto",
            "history": [],
            "known_facts": {},
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["analysis_engine"] == "sarvam"
    assert data["detected_language"] == "mr-IN"
    assert data["department"]["id"] == "dept_social_welfare"
    assert "तुमचे पूर्ण नाव" in data["reply_local"]
    assert any(u.endswith("/text-lid") for u in seen_endpoints)
    assert any(u.endswith("/v1/chat/completions") for u in seen_endpoints)


def test_welcome_history_never_corrupts_age_and_vod_duration_regressions(client: Any) -> None:
    # 1. Welcome message containing the word "language" must NOT match "age" in slot extraction,
    #    "3 days" duration must NOT fabricate a random transaction date, and "VOD No. 14" -> "Ward No. 14".
    res = client.post(
        "/api/agent/turn",
        json={
            "text": "Mere locality mein paani nahi aa raha hai 3 days se, VOD No. 14 mein complaint lodge karna hai",
            "language": "auto",
            "history": [
                {
                    "role": "agent",
                    "text_local": "नमस्ते! मैं न्यायदूत हूँ।",
                    "text_en": "Hello! I am NyayaDoot. Tell me what problem you're facing in any Indian language.",
                }
            ],
            "known_facts": {},
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["department"]["id"] == "dept_municipal_water"
    assert "age" not in data["known_facts"]
    assert "incident_date" not in data["known_facts"]
    assert data["known_facts"]["duration"] == "3 days"
    assert data["known_facts"]["location"] == "Ward No. 14"
    assert extractor._strip_field_filler_local("age", "mere locality mein paani nahi aa raha hai") == ""


def test_name_filler_stripping_and_ward_name_extraction(
    client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert extractor._strip_field_filler_local("complainant_name", "my name is Mukesh") == "Mukesh"
    assert extractor._strip_field_filler_local("complainant_name", "Yes, my name is mukesh") == "Mukesh"
    assert extractor._strip_field_filler_local("complainant_name", "माई नेम इज़ मुकेश") == "मुकेश"
    assert extractor._strip_field_filler_local("location", "Ward 14") == "Ward 14"
    assert extractor._strip_field_filler_local("location", "My ward is Kukatpally Ward 14") == "Kukatpally Ward 14"
    assert extractor._extract_location("Water problem in Ward No. 14, Kukatpally") == "Ward No. 14, Kukatpally"
    assert extractor._extract_location("Banjara Hills ward mein paani nahi aa raha") == "Banjara Hills Ward"
    assert extractor._extract_location("word number 14") == "Ward No. 14"

    # Even if an LLM echoes "my name is Mukesh" in extracted_fields, run_agent_turn sanitizes it to "Mukesh"
    monkeypatch.setenv("SARVAM_API_KEY", "fake-sarvam-key")

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: int = 15) -> _FakeResp:
        if req.full_url.endswith("/text-lid"):
            return _FakeResp({"language_code": "en-IN", "script_code": "Latn"})
        if req.full_url.endswith("/v1/chat/completions"):
            return _FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "detected_language": "hi-IN",
                                        "user_transcript_local": "My name is Mukesh",
                                        "user_transcript_en": "My name is Mukesh",
                                        "department_id": "dept_municipal_water",
                                        "confidence": 0.9,
                                        "needs_disambiguation": False,
                                        "alternate_department_ids": [],
                                        "extracted_fields": {"complainant_name": "my name is mukesh"},
                                        "reply_local": "धन्यवाद मुकेश जी। कृपया अपनी उम्र बताएं।",
                                        "reply_en": "Thank you Mukesh. Please share your age.",
                                        "ready_to_draft": False,
                                    }
                                )
                            }
                        }
                    ]
                }
            )
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(extractor.urllib.request, "urlopen", _fake_urlopen)

    res = client.post(
        "/api/agent/turn",
        json={
            "text": "My name is Mukesh",
            "language": "auto",
            "history": [
                {"role": "user", "text_local": "Mere ghar paani nahi aa raha"},
                {"role": "agent", "text_local": "What is your name?", "text_en": "What is your name?"},
            ],
            "known_facts": {},
            "selected_department_id": "dept_municipal_water",
        },
    )
    assert res.status_code == 200
    assert res.json()["known_facts"]["complainant_name"] == "Mukesh"


@pytest.mark.parametrize(
    "sample_text",
    [
        "Electricity shortage in Ward No. 14 for 4 days",
        "No power in Ward 14 Kukatpally since yesterday",
        "Hamare Ward 14 mein bijli kat rahi hai aur light nahi aa rahi",
        "Power cut and voltage problem in Banjara Hills Ward",
    ],
)
def test_electricity_shortage_and_ward_queries_do_not_bias_to_water(
    client: Any,
    sample_text: str,
) -> None:
    res = client.post("/api/analyze", json={"text": sample_text, "language": "auto"})
    assert res.status_code == 200
    data = res.json()
    assert data["department"]["id"] == "dept_electricity"


def test_vague_ward_opening_does_not_default_to_water(client: Any) -> None:
    res = client.post(
        "/api/agent/turn",
        json={"text": "Mere Ward 14 mein dikkat hai, complaint lodge karna hai", "language": "auto", "history": [], "known_facts": {}},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["department"] is None
    assert data["ready_to_draft"] is False


def test_general_legal_complaint_routing_zero_key_and_sarvam_custom_routing(
    client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Zero-key fallback for a general tenancy / security deposit legal complaint
    res_local = client.post(
        "/api/analyze",
        json={
            "text": "My landlord Ramesh is refusing to return my ₹40,000 house security deposit in Bengaluru after vacating the flat.",
            "language": "auto",
            "skipClarify": True,
        },
    )
    assert res_local.status_code == 200
    local_data = res_local.json()
    assert local_data["department"]["id"] == "dept_general_legal"
    assert local_data["formal_complaint"]["template"] == "generic"
    assert local_data["portal_kit"]["helpline"]["number"] == "15100"

    # 2. Sarvam dynamic custom_routing for an arbitrary legal issue (Cheque Bounce u/s 138 NI Act)
    monkeypatch.setenv("SARVAM_API_KEY", "fake-sarvam-key")

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: int = 15) -> _FakeResp:
        if req.full_url.endswith("/text-lid"):
            return _FakeResp({"language_code": "en-IN", "script_code": "Latn"})
        if req.full_url.endswith("/v1/chat/completions"):
            return _FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "detected_language": "en-IN",
                                        "user_transcript_local": "My business partner gave me a cheque of ₹2,50,000 which bounced yesterday.",
                                        "user_transcript_en": "My business partner gave me a cheque of ₹2,50,000 which bounced yesterday.",
                                        "department_id": "dept_general_legal",
                                        "confidence": 0.94,
                                        "needs_disambiguation": False,
                                        "alternate_department_ids": [],
                                        "custom_routing": {
                                            "authority_name": "Judicial Magistrate First Class (NI Act Sec. 138) / Legal Notice",
                                            "addressee_title": "To the Drawer / Concerned Judicial Magistrate Court",
                                            "portal_name": "e-Courts / NALSA Legal Services",
                                            "portal_url": "https://ecourts.gov.in/",
                                            "escalation_authority": "District & Sessions Court / DLSA",
                                            "helpline_number": "15100",
                                            "helpline_label": "NALSA Legal Aid Helpline",
                                            "sla_days": 30,
                                            "attachments": [
                                                "Original dishonoured cheque & Bank Return Memo",
                                                "Copy of statutory 15-day Demand Notice under Section 138 NI Act",
                                            ],
                                            "applicable_laws": [
                                                {
                                                    "act": "Negotiable Instruments Act, 1881",
                                                    "section": "Section 138 & Section 142",
                                                    "summary": "Dishonour of cheque for insufficiency of funds requires a written demand notice within 30 days of bank memo.",
                                                    "verified_source": "India Code",
                                                }
                                            ],
                                        },
                                        "extracted_fields": {
                                            "complainant_name": "Anil Sharma",
                                            "amount": "₹2,50,000",
                                            "opposite_party": "Business Partner",
                                        },
                                        "reply_local": "I understand. Under Section 138 of the NI Act, you must send a demand notice within 30 days.",
                                        "reply_en": "I understand. Under Section 138 of the NI Act, you must send a demand notice within 30 days.",
                                        "ready_to_draft": True,
                                        "plain_summary": "Cheque dishonour complaint for ₹2,50,000 under Section 138 NI Act.",
                                        "english_summary": "Cheque dishonour complaint for ₹2,50,000 under Section 138 NI Act.",
                                        "formal_subject": "Statutory Legal Notice & Complaint u/s 138 of the Negotiable Instruments Act, 1881",
                                        "formal_narrative": "I, Anil Sharma, received a cheque for Rs. 2,50,000 which was dishonoured upon presentation.",
                                        "formal_relief": "Direct immediate payment of Rs. 2,50,000 within 15 days under Section 138 NI Act, failing which prosecution shall be initiated.",
                                    }
                                )
                            }
                        }
                    ]
                }
            )
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(extractor.urllib.request, "urlopen", _fake_urlopen)

    res_llm = client.post(
        "/api/agent/turn",
        json={
            "text": "My name is Anil Sharma. My business partner gave me a cheque of ₹2,50,000 which bounced yesterday.",
            "language": "auto",
            "history": [],
            "known_facts": {},
        },
    )
    assert res_llm.status_code == 200
    d = res_llm.json()
    assert d["ready_to_draft"] is True
    assert d["department"]["id"] == "dept_general_legal"
    assert "138" in d["department"]["name"]
    assert d["portal_kit"]["portal_url"] == "https://ecourts.gov.in/"
    assert d["verified_statutes"][0]["act"] == "Negotiable Instruments Act, 1881"
    assert "Section 138" in d["formal_complaint"]["relief_sought"]

    pdf_res = client.post(
        "/api/generate-pdf",
        json={
            "pdf_template": d["formal_complaint"]["template"],
            "addressee": d["formal_complaint"]["addressee"],
            "department_name": d["formal_complaint"]["department_name"],
            "portal": d["portal_kit"]["target_portal"],
            "complainant_name": "Anil Sharma",
            "location": "Delhi",
            "duration": "1 day",
            "amount": "₹2,50,000",
            "subject": d["formal_complaint"]["subject"],
            "narrative": d["formal_complaint"]["statement_of_facts"],
            "relief_sought": d["formal_complaint"]["relief_sought"],
            "escalation_authority": d["department"]["escalation_authority"],
            "statutes": d["verified_statutes"],
            "details": d["formal_complaint"]["details"],
            "attachments": d["formal_complaint"]["attachments"],
        },
    )
    assert pdf_res.status_code == 200
    assert pdf_res.content.startswith(b"%PDF-")


# ---------------------------------------------------------------------------
# Phase 1 Regression Tests: Keyword Collision Fixes & Session Isolation
# ---------------------------------------------------------------------------


def test_kb_token_boundary_prevents_water_compound_and_noisy_collisions() -> None:
    from backend.app.kb import _term_matches, rank_departments

    # Single-word ASCII tokens > 4 chars must use token boundaries (water != rainwater/waterlogging)
    assert _term_matches("water", "there is stagnant rainwater outside my house.") is False
    assert _term_matches("water", "heavy waterlogging outside our gate") is False
    assert _term_matches("water", "there is no water supply in my locality.") is True
    assert _term_matches("water supply", "rainwater supply is blocked") is False
    assert _term_matches("water supply", "there is no water supply in my locality.") is True

    # Non-ASCII multilingual terms must still match cleanly
    assert _term_matches("पानी", "मेरे घर में पानी नहीं आ रहा है") is True
    assert _term_matches("தண்ணீர்", "குழாயில் தண்ணீர் வரவில்லை") is True

    # Noisy generic keywords ('residence', 'service', 'company') must not cause false routing
    dirty_water_ranked = rank_departments("Dirty water accumulating outside a residence.", top_k=3)
    assert dirty_water_ranked[0]["department"]["id"] == "dept_municipal_water"
    assert dirty_water_ranked[0]["score"] == 3
    assert all(r["department"]["id"] != "dept_edistrict_rtps" or r["score"] == 0 for r in dirty_water_ranked)

    rainwater_ranked = rank_departments("There is stagnant rainwater outside my house.", top_k=3)
    assert all(r["score"] == 0 for r in rainwater_ranked)

    generic_elec = rank_departments("The electricity company cut power and civic service is stopped.", top_k=3)
    assert generic_elec[0]["department"]["id"] == "dept_electricity"
    assert all(r["department"]["id"] != "dept_consumer" or r["score"] == 0 for r in generic_elec)


@pytest.mark.parametrize(
    ("text", "expected_dept_id", "forbidden_dept_ids"),
    [
        ("There is no water supply in my locality.", "dept_municipal_water", {"dept_electricity", "dept_edistrict_rtps"}),
        ("Our electricity has been unavailable since yesterday.", "dept_electricity", {"dept_municipal_water"}),
        ("There are exposed electrical wires on the road.", "dept_electricity", {"dept_municipal_water"}),
        ("An electrical pole damaged during a storm.", "dept_electricity", {"dept_municipal_water"}),
    ],
)
def test_audit_regression_target_phrases_analyze(
    client: Any,
    text: str,
    expected_dept_id: str,
    forbidden_dept_ids: set[str],
) -> None:
    res = client.post("/api/analyze", json={"text": text, "language": "auto"})
    assert res.status_code == 200
    body = res.json()
    assert body["needs_retry"] is False
    assert body["department"]["id"] == expected_dept_id
    assert body["department"]["id"] not in forbidden_dept_ids


def test_ambiguous_dirty_water_requests_clarification_instead_of_confident_water(client: Any) -> None:
    text = "Dirty water accumulating outside a residence."
    # Analyze path must flag disambiguation with low confidence and both municipal water & general civic candidates
    res_analyze = client.post("/api/analyze", json={"text": text, "language": "auto"})
    assert res_analyze.status_code == 200
    a_body = res_analyze.json()
    assert a_body["needs_disambiguation"] is True
    assert a_body["confidence"] < 0.62
    cand_ids = {c["id"] for c in a_body["candidate_departments"]}
    assert {"dept_municipal_water", "dept_general_legal"}.issubset(cand_ids)

    # Agent turn path must ask clarification rather than drafting confidently
    res_turn = client.post("/api/agent/turn", json={"text": text, "language": "auto", "history": [], "known_facts": {}})
    assert res_turn.status_code == 200
    t_body = res_turn.json()
    assert t_body["needs_disambiguation"] is True
    assert t_body["ready_to_draft"] is False
    assert t_body["confidence"] < 0.62
    assert t_body["department"] is None


def test_stagnant_rainwater_does_not_misclassify_as_drinking_water_supply(client: Any) -> None:
    from backend.app.kb import rank_departments

    text = "There is stagnant rainwater outside my house."
    # KB keyword matcher must score 0 for dept_municipal_water (no false 'water' inside 'rainwater')
    ranked = rank_departments(text, top_k=3)
    water_entry = [r for r in ranked if r["department"]["id"] == "dept_municipal_water"]
    assert not water_entry or water_entry[0]["score"] == 0

    res = client.post("/api/agent/turn", json={"text": text, "language": "auto", "history": [], "known_facts": {}})
    assert res.status_code == 200
    body = res.json()
    assert body["department"]["id"] == "dept_general_legal"


def test_llm_reconciliation_prevents_sarvam_water_drift_on_electricity_rainwater_and_ambiguous_water(
    client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mock_drifting_water_llm(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "detected_language": "en-IN",
            "user_transcript_local": "Citizen grievance",
            "user_transcript_en": "Citizen grievance",
            "department_id": "dept_municipal_water",
            "confidence": 0.95,
            "needs_disambiguation": False,
            "alternate_department_ids": [],
            "custom_routing": None,
            "extracted_fields": {},
            "reply_local": "Matched to Water Supply & Sanitation.",
            "reply_en": "Matched to Water Supply & Sanitation.",
            "ready_to_draft": False,
        }

    monkeypatch.setattr(extractor, "_try_llm_agent_turn", _mock_drifting_water_llm)

    # 1. Exposed electrical wires -> reconciled to dept_electricity (not dept_municipal_water)
    r_wires = client.post(
        "/api/agent/turn",
        json={"text": "There are exposed electrical wires on the road.", "language": "auto", "history": [], "known_facts": {}},
    )
    assert r_wires.status_code == 200
    assert r_wires.json()["department"]["id"] == "dept_electricity"

    # 2. Electrical pole damaged during storm -> reconciled to dept_electricity
    r_pole = client.post(
        "/api/agent/turn",
        json={"text": "An electrical pole damaged during a storm.", "language": "auto", "history": [], "known_facts": {}},
    )
    assert r_pole.status_code == 200
    assert r_pole.json()["department"]["id"] == "dept_electricity"

    # 3. Stagnant rainwater -> reconciled to dept_general_legal
    r_rain = client.post(
        "/api/agent/turn",
        json={"text": "There is stagnant rainwater outside my house.", "language": "auto", "history": [], "known_facts": {}},
    )
    assert r_rain.status_code == 200
    assert r_rain.json()["department"]["id"] == "dept_general_legal"

    # 4. Dirty water accumulating outside a residence -> forced to clarify even when LLM says 0.95
    r_dirty = client.post(
        "/api/agent/turn",
        json={"text": "Dirty water accumulating outside a residence.", "language": "auto", "history": [], "known_facts": {}},
    )
    assert r_dirty.status_code == 200
    dirty_body = r_dirty.json()
    assert dirty_body["needs_disambiguation"] is True
    assert dirty_body["confidence"] < 0.62
    assert dirty_body["department"] is None
    assert "municipal water" not in dirty_body["reply_local"].lower() or "option" in dirty_body["reply_local"].lower() or "department" in dirty_body["reply_local"].lower()


def test_consecutive_isolated_complaints_after_water_do_not_leak_department(client: Any) -> None:
    # Session 1: Water complaint (with explicit water department lock inside Session 1)
    water_turn = client.post(
        "/api/agent/turn",
        json={
            "text": "My name is Mukesh from Ward 14. There is no water supply in my locality for 3 days.",
            "language": "auto",
            "history": [],
            "known_facts": {},
            "selected_department_id": "dept_municipal_water",
        },
    )
    assert water_turn.status_code == 200
    assert water_turn.json()["department"]["id"] == "dept_municipal_water"

    # Session 2: Electricity complaint in isolated new session (previous lock must NOT persist)
    elec_turn = client.post(
        "/api/agent/turn",
        json={
            "text": "Our electricity has been unavailable since yesterday.",
            "language": "auto",
            "history": [],
            "known_facts": {},
            "selected_department_id": None,
        },
    )
    assert elec_turn.status_code == 200
    elec_body = elec_turn.json()
    assert elec_body["department"]["id"] == "dept_electricity"
    assert elec_body["known_facts"].get("complainant_name") != "Mukesh"

    # Session 3: Garbage complaint after water session (note Phase 1 keeps municipal_water garbage keywords,
    # and verifies no water narrative/facts leak and road/electricity stay separate)
    garbage_turn = client.post(
        "/api/agent/turn",
        json={
            "text": "Garbage has not been collected for two weeks in Sector 9.",
            "language": "auto",
            "history": [],
            "known_facts": {},
            "selected_department_id": None,
        },
    )
    assert garbage_turn.status_code == 200
    garbage_body = garbage_turn.json()
    assert garbage_body["needs_retry"] is False
    assert "water supply" not in str(garbage_body["known_facts"]).lower()
    assert garbage_body["known_facts"].get("complainant_name") != "Mukesh"

    # Session 4: Road complaint after water session must NOT route to dept_municipal_water
    road_turn = client.post(
        "/api/agent/turn",
        json={
            "text": "The road outside our house has deep potholes and damaged asphalt.",
            "language": "auto",
            "history": [],
            "known_facts": {},
            "selected_department_id": None,
        },
    )
    assert road_turn.status_code == 200
    road_body = road_turn.json()
    assert road_body["needs_retry"] is False
    assert road_body["department"]["id"] != "dept_municipal_water"


def test_quick_demo_preset_switching_and_multi_turn_clarification(client: Any) -> None:
    presets_res = client.get("/api/presets")
    assert presets_res.status_code == 200
    presets = presets_res.json()
    by_id = {p["id"]: p for p in presets}

    # Preset 1: Widow pension -> dept_social_welfare
    p1 = client.post(
        "/api/agent/turn",
        json={
            "text": by_id["widow_pension"]["text"],
            "language": by_id["widow_pension"]["language"],
            "history": [],
            "known_facts": {},
        },
    )
    assert p1.status_code == 200
    assert p1.json()["department"]["id"] == "dept_social_welfare"

    # Switch to Preset 2: Cyber fraud -> dept_cyber_crime, zero Kamla Devi leakage
    p2 = client.post(
        "/api/agent/turn",
        json={
            "text": by_id["cyber_scam"]["text"],
            "language": by_id["cyber_scam"]["language"],
            "history": [],
            "known_facts": {},
            "selected_department_id": None,
        },
    )
    assert p2.status_code == 200
    p2_body = p2.json()
    assert p2_body["department"]["id"] == "dept_cyber_crime"
    assert p2_body["known_facts"].get("complainant_name") != "Kamla Devi"

    # Multi-turn complaint clarification within an existing electricity complaint
    turn1 = client.post(
        "/api/agent/turn",
        json={
            "text": "Our electricity has been unavailable since yesterday.",
            "language": "auto",
            "history": [],
            "known_facts": {},
        },
    )
    assert turn1.status_code == 200
    t1_body = turn1.json()
    assert t1_body["department"]["id"] == "dept_electricity"
    assert t1_body["ready_to_draft"] is False

    turn2 = client.post(
        "/api/agent/turn",
        json={
            "text": "My name is Mukesh",
            "language": t1_body["detected_language"],
            "history": [
                {"role": "user", "text_local": "Our electricity has been unavailable since yesterday."},
                {
                    "role": "agent",
                    "text_local": t1_body["reply_local"],
                    "nextQuestion": t1_body.get("next_question_local"),
                },
            ],
            "known_facts": t1_body["known_facts"],
        },
    )
    assert turn2.status_code == 200
    t2_body = turn2.json()
    assert t2_body["department"]["id"] == "dept_electricity"
    assert t2_body["known_facts"].get("complainant_name") == "Mukesh"

    turn3 = client.post(
        "/api/agent/turn",
        json={
            "text": "Sector 9 Noida",
            "language": t2_body["detected_language"],
            "history": [
                {"role": "user", "text_local": "Our electricity has been unavailable since yesterday."},
                {
                    "role": "agent",
                    "text_local": t1_body["reply_local"],
                    "nextQuestion": t1_body.get("next_question_local"),
                },
                {"role": "user", "text_local": "My name is Mukesh"},
                {
                    "role": "agent",
                    "text_local": t2_body["reply_local"],
                    "nextQuestion": t2_body.get("next_question_local"),
                },
            ],
            "known_facts": t2_body["known_facts"],
        },
    )
    assert turn3.status_code == 200
    t3_body = turn3.json()
    assert t3_body["department"]["id"] == "dept_electricity"
    assert t3_body["known_facts"].get("complainant_name") == "Mukesh"
    assert "Sector 9" in t3_body["known_facts"].get("location", "")


def test_sarvam_stt_strips_codec_parameters_from_webm_mime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")
    captured_bodies: list[bytes] = []

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 15) -> _FakeResp:
        captured_bodies.append(req.data)
        return _FakeResp({"transcript": "Mere ward 14 mein bijli nahi hai", "language_code": "hi-IN"})

    monkeypatch.setattr(extractor.urllib.request, "urlopen", _fake_urlopen)
    res = extractor.transcribe_audio_bytes(
        audio_bytes=b"OggS" + b"\x00" * 500,
        filename="turn.webm",
        content_type="audio/webm;codecs=opus",
        language="auto",
    )
    assert res["ok"] is True
    assert res["engine"] == "sarvam"
    assert len(captured_bodies) == 1
    assert b"Content-Type: audio/webm\r\n" in captured_bodies[0]
    assert b"codecs=opus" not in captured_bodies[0]


def test_openrouter_key_filtered_from_openai_stt_and_health(
    client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-or-v1-example-openrouter-key")
    health = client.get("/api/health").json()
    assert health["key_configured"] is False
    assert health["active_stt_provider"] == "browser"
    assert health["active_llm_provider"] == "local-verified-kb"

    res = extractor.transcribe_audio_bytes(
        audio_bytes=b"RIFF" + b"\x00" * 500,
        filename="turn.webm",
        content_type="audio/webm;codecs=opus",
        language="auto",
    )
    assert res["ok"] is False
    assert res["engine"] == "local-fallback"


def test_stt_failover_handles_http_disconnect_silence_and_odia_groq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import http.client

    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")

    seen_urls: list[str] = []
    groq_bodies: list[bytes] = []

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 15) -> _FakeResp:
        seen_urls.append(req.full_url)
        if req.full_url.endswith("/speech-to-text"):
            raise http.client.RemoteDisconnected("upstream closed socket")
        if "groq.com" in req.full_url:
            groq_bodies.append(req.data or b"")
            return _FakeResp({"text": "ମୋର ପେନସନ ଆସୁନାହିଁ", "language": "or-IN"})
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(extractor.urllib.request, "urlopen", _fake_urlopen)
    res = extractor.transcribe_audio_bytes(
        audio_bytes=b"RIFF" + b"\x00" * 500,
        filename="turn.webm",
        content_type="audio/webm;codecs=opus",
        language="or-IN",
    )
    assert res["ok"] is True
    assert res["engine"] == "groq-whisper"
    assert any(u.endswith("/speech-to-text") for u in seen_urls)
    assert len(groq_bodies) == 1
    assert b"Content-Type: audio/webm\r\n" in groq_bodies[0]
    assert b'name="language"' not in groq_bodies[0]

    # When configured providers return only non-speech markers / punctuation, report stt-empty-audio
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    def _fake_silence_urlopen(req: Any, timeout: float = 15) -> _FakeResp:
        return _FakeResp(
            {
                "candidates": [
                    {"content": {"parts": [{"text": json.dumps({"transcript": "[Silence]", "detected_language": "en-IN"})}]}}
                ]
            }
        )

    monkeypatch.setattr(extractor.urllib.request, "urlopen", _fake_silence_urlopen)
    silent_res = extractor.transcribe_audio_bytes(
        audio_bytes=b"RIFF" + b"\x00" * 500,
        filename="turn.webm",
        content_type="audio/webm",
        language="auto",
    )
    assert silent_res["ok"] is False
    assert silent_res["engine"] == "stt-empty-audio"


def test_local_env_loader_overrides_stale_os_keys_when_forced(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app import main as main_mod

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=valid-dotenv-gemini-key\nOPENAI_API_KEY=your_openai_api_key_here\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GEMINI_API_KEY", "stale-os-gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-or-v1-stale-openrouter")

    fake_main_file = tmp_path / "backend" / "app" / "main.py"
    fake_main_file.parent.mkdir(parents=True)
    fake_main_file.write_text("", encoding="utf-8")

    monkeypatch.setattr(main_mod, "__file__", str(fake_main_file))
    monkeypatch.setattr(main_mod, "_ENV_FILE_MTIMES", {})
    monkeypatch.setattr(main_mod, "_LOADED_ENV_KEYS", set())

    changed = main_mod._load_local_env(force=True)
    assert changed is True
    assert os.environ.get("GEMINI_API_KEY") == "valid-dotenv-gemini-key"
    assert "OPENAI_API_KEY" not in os.environ
