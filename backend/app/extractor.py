"""Unstructured spoken narrative -> structured Indian grievance schema extractor."""

from __future__ import annotations

import base64
import http.client
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

_HTTP_CALL_EXCEPTIONS = (
    urllib.error.URLError,
    http.client.HTTPException,
    OSError,
    TimeoutError,
    KeyError,
    IndexError,
    ValueError,
    json.JSONDecodeError,
)

_WHISPER_SUPPORTED_LANGS = {
    "hi", "en", "te", "ta", "bn", "mr", "kn", "ml", "gu", "pa", "as", "ur",
}


def _clean_api_key(env_name: str) -> str:
    """Return trimmed provider key, filtering placeholder strings and mismatched OpenRouter keys."""
    key = os.getenv(env_name, "").strip()
    if not key or key.startswith("your_"):
        return ""
    if env_name == "OPENAI_API_KEY" and key.startswith("sk-or-"):
        return ""
    return key


def _log_provider_error(provider: str, exc: Exception) -> None:
    """Log external provider failures without exposing credentials."""
    if isinstance(exc, urllib.error.HTTPError):
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:240]
        except Exception:
            detail = str(exc.reason)
        logger.warning("%s API failed with HTTP %s: %s", provider, exc.code, detail)
    else:
        logger.warning("%s API error (%s): %s", provider, type(exc).__name__, exc)

from .kb import (
    DEPARTMENTS,
    GENERAL_LEGAL_DEPT,
    get_department_by_id,
    get_verified_statutes,
    rank_departments,
)
from .pipeline import (
    build_submission_instructions,
    evaluate_phase2_pipeline,
    prompt_taxonomy_catalog,
    sync_legacy_department_with_phase2,
)
from .taxonomy import TAXONOMY_VERSION, get_category_by_id, legacy_dept_for_category

GOVERNANCE_STT_HINTS = (
    "Indian civic grievance terms: tehsil, block, patwari, Aadhaar, ration, kotedar, "
    "thana, FIR, UTR, e-KYC, vidhwa pension, MGNREGA, job card, PM-JAY, Ayushman, "
    "RTPS, dakhil-kharij, CPGRAMS, consumer court, e-District."
)

LANGUAGE_PROMPTS: dict[str, dict[str, str]] = {
    "hi-IN": {
        "label": "हिन्दी (Hindi)",
        "welcome_voice": "नमस्ते! बताइए आपको क्या समस्या है, बस अपनी भाषा में बोलिए।",
        "disambiguate_voice": "आपकी समस्या इनमें से किस विभाग से जुड़ी है? कृपया सही विकल्प चुनें।",
        "summary_prefix": "आपकी शिकायत का सारांश तैयार है:",
        "ask_default": "कृपया यह आवश्यक जानकारी बताएं:",
        "noise_retry": "आस-पास शोर है और आखिरी बात साफ नहीं सुनाई दी। कृपया माइक के पास आकर दोबारा बोलें।",
        "vent_retry": "मैं समझ सकता हूँ कि आप परेशान हैं। कृपया एक छोटे वाक्य में बताएं कि क्या गलत हुआ और किस सरकारी दफ्तर या सेवा की बात है?",
        "short_retry": "आवाज़ बहुत छोटी थी। कृपया अपनी समस्या 1-2 साफ वाक्यों में बोलें।",
        "confirm_ask": "क्या मैं आपका पीडीएफ और पोर्टल फ़ॉर्म बना दूँ? हाँ बोलें, या बताएं क्या बदलना है।",
        "next_step_voice": "आपका शिकायत पीडीएफ तैयार हो गया है। अब नीचे दिए गए पोर्टल लिंक को खोलें और कॉपी किए गए बॉक्स वहां पेस्ट करके सबमिट करें।",
    },
    "bho-IN": {
        "label": "भोजपुरी (Bhojpuri)",
        "welcome_voice": "परनाम! बताईं का दिक्कत बा, बस आपन भाषा में बोलीं।",
        "disambiguate_voice": "राउर दिक्कत इनमें से कवन विभाग से जुड़ल बा? कृपया सही विकल्प पर टैप करीं।",
        "summary_prefix": "राउर शिकायत के सार तैयार बा:",
        "ask_default": "कृपया ई जरूरी जानकारी बता दीं:",
        "noise_retry": "आस-पास हल्ला बा आ आखिरी बात साफ ना सुनाइल। कृपया माइक के नजदीक आ के फिर से बोलीं।",
        "vent_retry": "हम समझत बानी रउआ परेशान बानी। कृपया एक लाइन में बताईं का गलत भइल आ कवन दफ्तर के मामला बा?",
        "short_retry": "बात बहुत छोट रहे। कृपया आपन समस्या 1-2 साफ लाइन में बताईं।",
        "confirm_ask": "का हम राउर पीडीएफ आ पोर्टल बॉक्स बना दीं? हाँ बोलीं, भा बताईं का बदले के बा।",
        "next_step_voice": "राउर शिकायत पीडीएफ तैयार हो गइल बा। अब नीचे देवल पोर्टल खोल के कॉपी कइल जानकारी ओहमें डाल दीं।",
    },
    "te-IN": {
        "label": "తెలుగు (Telugu)",
        "welcome_voice": "నమస్కారం! మీ సమస్య ఏమిటో మీ భాషలో చెప్పండి.",
        "disambiguate_voice": "మీ ఫిర్యాదు వీటిలో ఏ విభాగానికి సంబంధించినదో ఎంచుకోండి.",
        "summary_prefix": "మీ ఫిర్యాదు సారాంశం సిద్ధంగా ఉంది:",
        "ask_default": "దయచేసి ఈ ముఖ్యమైన వివరాన్ని చెప్పండి:",
        "noise_retry": "చుట్టూ శబ్దం ఎక్కువగా ఉంది, చివరి మాట సరిగ్గా వినిపించలేదు. దయచేసి మైక్ దగ్గరగా మళ్ళీ చెప్పండి.",
        "vent_retry": "మీ బాధ నాకు అర్థమైంది. దయచేసి ఒక చిన్న వాక్యంలో ఏమి జరిగిందో మరియు ఏ ఆఫీసు గురించో చెప్పండి.",
        "short_retry": "మాట చాలా చిన్నదిగా ఉంది. దయచేసి మీ సమస్యను 1-2 వాక్యాలలో స్పష్టంగా చెప్పండి.",
        "confirm_ask": "నేను మీ PDF మరియు పోర్టల్ ఫీల్డ్స్ తయారు చేయనా? అవును అని చెప్పండి, లేదా ఏమి మార్చాలో చెప్పండి.",
        "next_step_voice": "మీ ఫిర్యాదు PDF సిద్ధమైంది. ఇప్పుడు క్రింది పోర్టల్ లింక్‌ను తెరిచి, కాపీ చేసిన వివరాలను అక్కడ పేస్ట్ చేసి సబ్మిట్ చేయండి.",
    },
    "bn-IN": {
        "label": "বাংলা (Bengali)",
        "welcome_voice": "নমস্কার! আপনার কী সমস্যা হয়েছে তা নিজের ভাষায় বলুন।",
        "disambiguate_voice": "আপনার অভিযোগ নিচের কোন বিভাগের সাথে সম্পর্কিত? অনুগ্রহ করে সঠিক বিকল্পটি বেছে নিন।",
        "summary_prefix": "আপনার অভিযোগের সারসংক্ষেপ তৈরি হয়েছে:",
        "ask_default": "অনুগ্রহ করে এই প্রয়োজনীয় তথ্যটি দিন:",
        "noise_retry": "চারপাশে শব্দ থাকায় শেষের অংশ স্পষ্ট শোনা যায়নি। অনুগ্রহ করে মাইকের কাছে এসে আবার বলুন।",
        "vent_retry": "আপনার কষ্ট বুঝতে পারছি। অনুগ্রহ করে এক লাইনে বলুন কী সমস্যা হয়েছে এবং কোন সরকারি দপ্তরের বিষয়?",
        "short_retry": "কথা খুব ছোট ছিল। অনুগ্রহ করে আপনার সমস্যা ১-২টি স্পষ্ট বাক্যে বলুন।",
        "confirm_ask": "আমি কি আপনার পিডিএফ এবং পোর্টাল ফিল্ড তৈরি করব? হ্যাঁ বলুন, অথবা কী পরিবর্তন করতে হবে তা জানান।",
        "next_step_voice": "আপনার অভিযোগের পিডিএফ তৈরি হয়ে গেছে। এবার নিচের পোর্টাল লিংক খুলে কপি করা তথ্য সেখানে পেস্ট করে জমা দিন।",
    },
    "mr-IN": {
        "label": "मराठी (Marathi)",
        "welcome_voice": "नमस्कार! तुम्हाला काय अडचण आहे ते तुमच्या भाषेत सांगा.",
        "disambiguate_voice": "तुमची तक्रार खालीलपैकी कोणत्या विभागाशी संबंधित आहे? कृपया योग्य पर्याय निवडा.",
        "summary_prefix": "तुमच्या तक्रारीचा सारांश तयार आहे:",
        "ask_default": "कृपया ही आवश्यक माहिती सांगा:",
        "noise_retry": "आजूबाजूला आवाज असल्यामुळे शेवटचा भाग नीट ऐकू आला नाही. कृपया माईकजवळ येऊन पुन्हा सांगा.",
        "vent_retry": "तुमची अडचण मी समजू शकतो. कृपया एका सोप्या वाक्यात सांगा की काय चूक झाली आणि कोणत्या कार्यालयाशी संबंधित आहे?",
        "short_retry": "आवाज खूप छोटा होता. कृपया तुमची समस्या १-२ स्पष्ट वाक्यांत सांगा.",
        "confirm_ask": "मी तुमची पीडीएफ आणि पोर्टल माहिती तयार करू का? हो म्हणा, किंवा काय बदलायचे ते सांगा.",
        "next_step_voice": "तुमची तक्रार पीडीएफ तयार झाली आहे. आता खालील पोर्टल लिंक उघडून कॉपी केलेली माहिती तेथे पेस्ट करा.",
    },
    "en-IN": {
        "label": "English (India)",
        "welcome_voice": "Namaste, tell me what problem you are facing, just speak in your own language.",
        "disambiguate_voice": "Your issue could match more than one department. Please tap the correct option below.",
        "summary_prefix": "Here is your grievance summary for confirmation:",
        "ask_default": "Please share this required detail:",
        "noise_retry": "There is noise around you and I missed the last part. Could you repeat just the key detail closer to the mic?",
        "vent_retry": "I hear how stressful this is. In one simple line, could you tell me what went wrong and which office or service was involved?",
        "short_retry": "Audio was too short or unclear. Please speak your problem in 1 to 2 clear sentences.",
        "confirm_ask": "Should I create your PDF and portal fields? Say Yes to confirm, or tell me what to change.",
        "next_step_voice": "Your petition PDF is ready. Next, tap Open Portal below and paste each copy-ready box into the form.",
    },
    "ta-IN": {
        "label": "தமிழ் (Tamil)",
        "welcome_voice": "வணக்கம்! உங்கள் பிரச்சனை என்ன என்பதை உங்கள் மொழியில் சொல்லுங்கள்.",
        "disambiguate_voice": "உங்கள் புகார் கீழே உள்ள எந்தத் துறையுடன் தொடர்புடையது? சரியான விருப்பத்தைத் தேர்ந்தெடுக்கவும்.",
        "summary_prefix": "உங்கள் புகார் சுருக்கம் தயாராக உள்ளது:",
        "ask_default": "தயவுசெய்து இந்த தேவையான தகவலைப் பகிரவும்:",
        "noise_retry": "சுற்றிலும் சத்தம் அதிகமாக உள்ளது. மைக்கின் அருகில் மீண்டும் தெளிவாகச் சொல்லவும்.",
        "vent_retry": "உங்கள் சிரமத்தை நான் புரிந்துகொள்கிறேன். என்ன தவறு நடந்தது மற்றும் எந்த அலுவலகம் என்பதை ஒரு வரியில் சொல்லுங்கள்.",
        "short_retry": "பேச்சு மிகவும் குறைவாக இருந்தது. 1-2 தெளிவான வாக்கியங்களில் சொல்லவும்.",
        "confirm_ask": "உங்கள் PDF மற்றும் போர்ட்டல் படிவத்தை உருவாக்கவா?",
        "next_step_voice": "உங்கள் புகார் PDF தயாராக உள்ளது. கீழே உள்ள இணையதளத்தில் விவரங்களைப் பதிவு செய்யலாம்.",
    },
    "kn-IN": {
        "label": "ಕನ್ನಡ (Kannada)",
        "welcome_voice": "ನಮಸ್ಕಾರ! ನಿಮ್ಮ ಸಮಸ್ಯೆ ಏನು ಎಂಬುದನ್ನು ನಿಮ್ಮ ಭಾಷೆಯಲ್ಲಿ ಹೇಳಿ.",
        "disambiguate_voice": "ನಿಮ್ಮ ದೂರು ಕೆಳಗಿನ ಯಾವ ಇಲಾಖೆಗೆ ಸಂಬಂಧಿಸಿದೆ? ದಯವಿಟ್ಟು ಸರಿಯಾದ ಆಯ್ಕೆಯನ್ನು ಆರಿಸಿ.",
        "summary_prefix": "ನಿಮ್ಮ ದೂರಿನ ಸಾರಾಂಶ ಸಿದ್ಧವಾಗಿದೆ:",
        "ask_default": "ದಯವಿಟ್ಟು ಈ ಅಗತ್ಯ ಮಾಹಿತಿಯನ್ನು ನೀಡಿ:",
        "noise_retry": "ಸುತ್ತಲೂ ಶಬ್ದ ಹೆಚ್ಚಾಗಿದೆ. ದಯವಿಟ್ಟು ಮೈಕ್ ಹತ್ತಿರ ಬಂದು ಮತ್ತೆ ಸ್ಪಷ್ಟವಾಗಿ ಹೇಳಿ.",
        "vent_retry": "ನಿಮ್ಮ ತೊಂದರೆ ನನಗೆ ಅರ್ಥವಾಗಿದೆ. ಏನು ತಪ್ಪಾಗಿದೆ ಮತ್ತು ಯಾವ ಕಚೇರಿ ಎಂಬುದನ್ನು ಒಂದು ಸಾಲಿನಲ್ಲಿ ಹೇಳಿ.",
        "short_retry": "ಮಾತು ತುಂಬಾ ಚಿಕ್ಕದಾಗಿತ್ತು. ದಯವಿಟ್ಟು 1-2 ಸ್ಪಷ್ಟ ವಾಕ್ಯಗಳಲ್ಲಿ ಹೇಳಿ.",
        "confirm_ask": "ನಿಮ್ಮ PDF ಮತ್ತು ಪೋರ್ಟಲ್ ವಿವರಗಳನ್ನು ಸಿದ್ಧಪಡಿಸಬೇಕೆ?",
        "next_step_voice": "ನಿಮ್ಮ ದೂರು PDF ಸಿದ್ಧವಾಗಿದೆ. ಕೆಳಗಿನ ಅಧಿಕೃತ ಪೋರ್ಟಲ್ ತೆರೆದು ಸಲ್ಲಿಸಿ.",
    },
    "ml-IN": {
        "label": "മലയാളം (Malayalam)",
        "welcome_voice": "നമസ്കാരം! നിങ്ങളുടെ പ്രശ്നം എന്താണെന്ന് സ്വന്തം ഭാഷയിൽ പറയൂ.",
        "disambiguate_voice": "നിങ്ങളുടെ പരാതി താഴെ പറയുന്ന ഏത് വകുപ്പുമായി ബന്ധപ്പെട്ടിരിക്കുന്നു? ശരിയായ ഓപ്ഷൻ തിരഞ്ഞെടുക്കുക.",
        "summary_prefix": "നിങ്ങളുടെ പരാതിയുടെ സംഗ്രഹം തയ്യാറാണ്:",
        "ask_default": "ദയവായി ഈ ആവശ്യമായ വിവരം നൽകുക:",
        "noise_retry": "ചുറ്റും ശബ്ദമുണ്ട്. മൈക്കിന് അടുത്ത് വന്ന് വീണ്ടും വ്യക്തമായി പറയുക.",
        "vent_retry": "നിങ്ങളുടെ ബുദ്ധിമുട്ട് മനസ്സിലാകുന്നു. എന്താണ് സംഭവിച്ചതെന്ന് ഒരു വരിയിൽ വ്യക്തമാക്കാമോ?",
        "short_retry": "ശബ്ദം വളരെ കുറവായിരുന്നു. ദയവായി 1-2 വ്യക്തമായ വാചകങ്ങളിൽ പറയുക.",
        "confirm_ask": "നിങ്ങളുടെ PDF ഉം പോർട്ടൽ വിവരങ്ങളും തയ്യാറാക്കട്ടെ?",
        "next_step_voice": "നിങ്ങളുടെ പരാതി PDF തയ്യാറായി. താഴെയുള്ള പോർട്ടൽ വഴി സമർപ്പിക്കാം.",
    },
    "gu-IN": {
        "label": "ગુજરાતી (Gujarati)",
        "welcome_voice": "નમસ્તે! તમને શું સમસ્યા છે તે તમારી ભાષામાં જણાવો.",
        "disambiguate_voice": "તમારી ફરિયાદ નીચેનામાંથી કયા વિભાગ સાથે સંબંધિત છે? યોગ્ય વિકલ્પ પસંદ કરો.",
        "summary_prefix": "તમારી ફરિયાદનો સારાંશ તૈયાર છે:",
        "ask_default": "કૃપા કરીને આ જરૂરી માહિતી આપો:",
        "noise_retry": "આજુબાજુ ઘોંઘાટ છે. કૃપા કરીને માઈક પાસે આવીને ફરીથી સ્પષ્ટ બોલો.",
        "vent_retry": "હું તમારી મુશ્કેલી સમજું છું. કૃપા કરીને એક વાક્યમાં જણાવો કે શું થયું અને કઈ ઓફિસની વાત છે?",
        "short_retry": "અવાજ ખૂબ ટૂંકો હતો. કૃપા કરીને 1-2 સ્પષ્ટ વાક્યોમાં તમારી સમસ્યા જણાવો.",
        "confirm_ask": "શું હું તમારી PDF અને પોર્ટલ વિગતો તૈયાર કરું?",
        "next_step_voice": "તમારી ફરિયાદ PDF તૈયાર છે. નીચેની સત્તાવાર વેબસાઇટ પર સબમિટ કરો.",
    },
    "pa-IN": {
        "label": "ਪੰਜਾਬੀ (Punjabi)",
        "welcome_voice": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਆਪਣੀ ਸਮੱਸਿਆ ਆਪਣੀ ਭਾਸ਼ਾ ਵਿੱਚ ਦੱਸੋ।",
        "disambiguate_voice": "ਤੁਹਾਡੀ ਸ਼ਿਕਾਇਤ ਹੇਠਾਂ ਦਿੱਤੇ ਕਿਸ ਵਿਭਾਗ ਨਾਲ ਸਬੰਧਤ ਹੈ? ਸਹੀ ਵਿਕਲਪ ਚੁਣੋ।",
        "summary_prefix": "ਤੁਹਾਡੀ ਸ਼ਿਕਾਇਤ ਦਾ ਸਾਰ ਤਿਆਰ ਹੈ:",
        "ask_default": "ਕਿਰਪਾ ਕਰਕੇ ਇਹ ਜ਼ਰੂਰੀ ਜਾਣਕਾਰੀ ਦਿਓ:",
        "noise_retry": "ਆਸ-ਪਾਸ ਸ਼ੋਰ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਮਾਈਕ ਦੇ ਨੇੜੇ ਆ ਕੇ ਦੁਬਾਰਾ ਸਾਫ਼ ਬੋਲੋ।",
        "vent_retry": "ਮੈਂ ਤੁਹਾਡੀ ਪਰੇਸ਼ਾਨੀ ਸਮਝਦਾ ਹਾਂ। ਕਿਰਪਾ ਕਰਕੇ ਇੱਕ ਲਾਈਨ ਵਿੱਚ ਦੱਸੋ ਕੀ ਗਲਤ ਹੋਇਆ।",
        "short_retry": "ਗੱਲ ਬਹੁਤ ਛੋਟੀ ਸੀ। ਕਿਰਪਾ ਕਰਕੇ 1-2 ਸਾਫ਼ ਵਾਕਾਂ ਵਿੱਚ ਦੱਸੋ।",
        "confirm_ask": "ਕੀ ਮੈਂ ਤੁਹਾਡੀ PDF ਅਤੇ ਪੋਰਟਲ ਫਾਰਮ ਤਿਆਰ ਕਰਾਂ?",
        "next_step_voice": "ਤੁਹਾਡੀ ਸ਼ਿਕਾਇਤ PDF ਤਿਆਰ ਹੈ। ਹੇਠਾਂ ਦਿੱਤੇ ਪੋਰਟਲ 'ਤੇ ਦਰਜ ਕਰੋ।",
    },
    "or-IN": {
        "label": "ଓଡ଼ିଆ (Odia)",
        "welcome_voice": "ନମସ୍କାର! ଆପଣଙ୍କ ସମସ୍ୟା କଣ ତାହା ନିଜ ଭାଷାରେ କୁହନ୍ତୁ।",
        "disambiguate_voice": "ଆପଣଙ୍କ ଅଭିଯୋଗ ନିମ୍ନଲିଖିତ କେଉଁ ବିଭାଗ ସହ ଜଡ଼ିତ? ଦୟାକରି ସଠିକ୍ ବିକଳ୍ਪ ବାଛନ୍ତୁ।",
        "summary_prefix": "ଆପଣଙ୍କ ଅଭିଯୋଗର ସାରାଂଶ ପ୍ରସ୍ତୁତ ଅଛି:",
        "ask_default": "ଦୟାକରି ଏହି ଆବଶ୍ୟକୀୟ ସୂଚନା ଦିଅନ୍ତୁ:",
        "noise_retry": "ଚାରିପାଖରେ ଶବ୍ଦ ଅଛି। ଦୟାକରି ମାଇକ୍ ପାଖରେ ପୁଣି ସ୍ପଷ୍ଟ ଭାବରେ କୁହନ୍ତୁ।",
        "vent_retry": "ମୁଁ ଆପଣଙ୍କ ଅସୁବିଧା ବୁଝୁଛି। ଦୟାକରି ଗୋଟିଏ ବାକ୍ୟରେ କୁହନ୍ତୁ କଣ ଅସୁବିଧା ହୋଇଛି।",
        "short_retry": "କଥା ବହୁତ ଛୋଟ ଥିଲା। ଦୟାକରି ୧-୨ଟି ସ୍ପଷ୍ଟ ବାକ୍ୟରେ କୁହନ୍ତୁ।",
        "confirm_ask": "ମୁଁ ଆପଣଙ୍କ PDF ଏବଂ ପୋର୍ଟାଲ୍ ବିବରଣୀ ପ୍ରସ୍ତୁତ କରିବି କି?",
        "next_step_voice": "ଆପଣଙ୍କ ଅଭିଯୋଗ PDF ପ୍ରସ୍ତୁତ। ତଳେ ଥିବା ପୋର୍ଟାଲରେ ଦାଖਲ କରନ୍ତୁ।",
    },
    "as-IN": {
        "label": "অসমীয়া (Assamese)",
        "welcome_voice": "নমস্কাৰ! আপোনাৰ সমস্যাটো নিজৰ ভাষাত কওক।",
        "disambiguate_voice": "আপোনাৰ অভিযোগ তলৰ কোনটো বিভাগৰ সৈতে জড়িত? অনুগ্ৰহ কৰি সঠিক বিকল্প বাছনি কৰক।",
        "summary_prefix": "আপোনাৰ অভিযোগৰ সাৰাংশ সাজু হৈছে:",
        "ask_default": "অনুগ্ৰহ কৰি এই প্ৰয়োজনীয় তথ্য দিয়ক:",
        "noise_retry": "চাৰিওফালে শব্দ আছে। অনুগ্ৰহ কৰি মাইকৰ ওচৰত পুনৰ স্পষ্টকৈ কওক।",
        "vent_retry": "মই আপোনাৰ অসুবিধা বুজি পাইছোঁ। অনুগ্ৰহ কৰি এটা বাক্যত কওক কি সমস্যা হৈছে।",
        "short_retry": "কথা বহুত চুটি আছিল। অনুগ্ৰহ কৰি ১-২ টা স্পষ্ট বাক্যত কওক।",
        "confirm_ask": "মই আপোনাৰ PDF আৰু পৰ্টেলৰ বিৱৰণ সাজু কৰিমনে?",
        "next_step_voice": "আপোনাৰ অভিযোগ PDF সাজু। তলৰ পৰ্টেলত দাখিল কৰক।",
    },
    "ur-IN": {
        "label": "اردو (Urdu)",
        "welcome_voice": "آداب! براہ کرم اپنا مسئلہ اپنی زبان میں بیان کریں۔",
        "disambiguate_voice": "آپ کی شکایت ان میں سے کس محکمے سے متعلق ہے؟ براہ کرم صحیح آپشن منتخب کریں۔",
        "summary_prefix": "آپ کی شکایت کا خلاصہ تیار ہے:",
        "ask_default": "براہ کرم یہ ضروری معلومات فراہم کریں:",
        "noise_retry": "آس پاس شور ہے۔ براہ کرم مائیک کے قریب آ کر دوبارہ صاف بولیں۔",
        "vent_retry": "میں آپ کی پریشانی سمجھتا ہوں۔ براہ کرم ایک مختصر جملے میں بتائیں کیا مسئلہ ہوا ہے۔",
        "short_retry": "آواز بہت مختصر تھی۔ براہ کرم 1-2 واضح جملوں میں مسئلہ بتائیں۔",
        "confirm_ask": "کیا میں آپ کا پی ڈی ایف اور پورٹل فارم تیار کروں؟",
        "next_step_voice": "آپ کی شکایت کی پی ڈی ایف تیار ہے۔ نیچے دیے گئے پورٹل پر جمع کرائیں۔",
    },
}

SUPPORTED_LANGUAGE_CODES: tuple[str, ...] = tuple(LANGUAGE_PROMPTS.keys())

FIELD_LABELS: dict[str, str] = {
    "complainant_name": "Complainant Name",
    "age": "Applicant Age",
    "location": "Location / Ward / District",
    "duration": "Pending Duration",
    "amount": "Disputed / Claim Amount",
    "bank_name": "Bank / NBFC / UPI App",
    "utr_number": "UTR / Transaction Ref. No.",
    "incident_date": "Incident / Transaction Date",
    "first_complaint_date": "First Complaint Date",
    "fraud_type": "Type of Cyber Fraud",
    "incident_datetime": "Incident Date & Time",
    "suspect_details": "Suspect Phone / UPI / Account",
    "ration_card_no": "Ration Card No. & Type",
    "dealer_name": "FPS Dealer / Shop",
    "job_card_no": "MGNREGA Job Card / Worksite",
    "days_worked": "Days Worked & Period",
    "employer_name": "Panchayat / Employer",
    "police_station": "Refusing Police Station",
    "refusal_date": "Date of FIR Refusal",
    "accused_details": "Accused Details",
    "hospital_name": "Hospital Name & City",
    "pmjay_id": "Ayushman / PM-JAY ID",
    "certificate_type": "Certificate / Service Type",
    "application_no": "Application / Ack. No.",
    "consumer_no": "Electricity Consumer / CA No.",
    "company_name": "Seller / Company / Brand",
    "target_authority": "Public Authority (PIO)",
    "pension_id": "Pension / Beneficiary ID",
    "opposite_party": "Opposite Party / Respondent",
    "reference_no": "Reference / Case / Document No.",
}

FIELD_VOICE_PROMPTS: dict[str, dict[str, str]] = {
    "complainant_name": {
        "hi-IN": "कृपया शिकायतकर्ता का पूरा नाम बताएं।",
        "bho-IN": "रउआ आपन पूरा नाम बता दीं।",
        "te-IN": "దయచేసి ఫిర్యాదుదారుడి పూర్తి పేరు చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে অভিযোগকারীর পুরো নাম বলুন।",
        "mr-IN": "कृपया तक्रारदाराचे पूर्ण नाव सांगा.",
        "ta-IN": "தயவுசெய்து புகார்தாரரின் முழுப் பெயரைச் சொல்லுங்கள்.",
        "kn-IN": "ದಯವಿಟ್ಟು ದೂರುದಾರರ ಪೂರ್ಣ ಹೆಸರನ್ನು ಹೇಳಿ.",
        "ml-IN": "ദയവായി പരാതിക്കാരന്റെ മുഴുവൻ പേര് പറയുക.",
        "gu-IN": "કૃપા કરીને ફરિયાદીનું પૂરું નામ જણાવો.",
        "pa-IN": "ਕਿਰਪਾ ਕਰਕੇ ਸ਼ਿਕਾਇਤਕਰਤਾ ਦਾ ਪੂਰਾ ਨਾਮ ਦੱਸੋ।",
        "or-IN": "ଦୟାକରି ଅଭିଯୋଗକାରୀଙ୍କ ପୂରା ନାମ କୁହନ୍ତୁ।",
        "en-IN": "Please share the complainant's full name for the formal complaint.",
    },
    "age": {
        "hi-IN": "कृपया शिकायतकर्ता की उम्र (वर्षों में) बताएं।",
        "bho-IN": "रउआ आपन उमर (साल में) बता दीं।",
        "te-IN": "దయచేసి ఫిర్యాదుదారుడి వయస్సు (సంవత్సరాలలో) చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে অভিযোগকারীর বয়স (বছরে) বলুন।",
        "mr-IN": "कृपया तक्रारदाराचे वय (वर्षांत) सांगा.",
        "ta-IN": "தயவுசெய்து புகார்தாரரின் வயதை (ஆண்டுகளில்) சொல்லுங்கள்.",
        "kn-IN": "ದಯವಿಟ್ಟು ದೂರುದಾರರ ವಯಸ್ಸನ್ನು (ವರ್ಷಗಳಲ್ಲಿ) ಹೇಳಿ.",
        "ml-IN": "ദയവായി പരാതിക്കാരന്റെ പ്രായം (വർഷത്തിൽ) പറയുക.",
        "gu-IN": "કૃપા કરીને ફરિયાદીની ઉંમર (વર્ષમાં) જણાવો.",
        "pa-IN": "ਕਿਰਪਾ ਕਰਕੇ ਸ਼ਿਕਾਇਤਕਰਤਾ ਦੀ ਉਮਰ (ਸਾਲਾਂ ਵਿੱਚ) ਦੱਸੋ।",
        "or-IN": "ଦୟାକରି ଅଭିଯୋଗକାରୀଙ୍କ ବୟସ (ବର୍ଷରେ) କୁହନ୍ତୁ।",
        "en-IN": "Please share the complainant's age (in years).",
    },
    "amount": {
        "hi-IN": "इस मामले में कुल कितनी राशि (₹) फंसी है या क्लेम की जानी है?",
        "bho-IN": "एह मामला में केतना पइसा (₹) फंसल बा भा वापस चाहीं?",
        "te-IN": "ఈ ఫిర్యాదులో చిక్కుకున్న లేదా క్లెయిమ్ చేస్తున్న మొత్తం (₹) ఎంత?",
        "bn-IN": "এই অভিযোগে কত টাকা (₹) জড়িত বা ফেরত দাবি করছেন?",
        "mr-IN": "या तक्रारीत एकूण किती रक्कम (₹) अडकली आहे किंवा परतावा हवा आहे?",
        "en-IN": "What is the disputed or claim amount (in ₹)?",
    },
    "location": {
        "hi-IN": "कृपया अपना जिला, ब्लॉक, वार्ड या पता बताएं।",
        "bho-IN": "रउआ आपन जिला, ब्लॉक भा वार्ड नंबर बता दीं।",
        "te-IN": "దయచేసి మీ జిల్లా, మండలం లేదా వార్డు నంబర్ చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে আপনার জেলা, ব্লক বা ওয়ার্ড নম্বর বলুন।",
        "mr-IN": "कृपया तुमचा जिल्हा, तालुका किंवा प्रभाग क्रमांक सांगा.",
        "en-IN": "Please share your district, block, ward, or full address.",
    },
    "duration": {
        "hi-IN": "यह समस्या कितने दिनों या महीनों से लंबित है?",
        "bho-IN": "ई दिक्कत केतना दिन भा महीना से चल रहल बा?",
        "te-IN": "ఈ సమస్య ఎన్ని రోజులు లేదా నెలలుగా పెండింగ్‌లో ఉంది?",
        "bn-IN": "এই সমস্যাটি কত দিন বা মাস ধরে চলছে?",
        "mr-IN": "ही समस्या किती दिवस किंवा महिन्यांपासून प्रलंबित आहे?",
        "en-IN": "Since how many days or months has this issue been pending?",
    },
    "bank_name": {
        "hi-IN": "कृपया बैंक, NBFC या पेमेंट ऐप का नाम बताएं।",
        "bho-IN": "कृपया बैंक, NBFC भा पेमेंट ऐप के नाम बता दीं।",
        "te-IN": "దయచేసి బ్యాంక్, NBFC లేదా UPI యాప్ పేరు చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে ব্যাংক, NBFC বা পেমেন্ট অ্যাপের নাম বলুন।",
        "mr-IN": "कृपया बँक, NBFC किंवा पेमेंट अ‍ॅपचे नाव सांगा.",
        "en-IN": "Which Bank, NBFC, or UPI app is involved in this dispute?",
    },
    "utr_number": {
        "hi-IN": "कृपया लेनदेन की UTR या रेफरेंस संख्या बताएं (यदि उपलब्ध हो)।",
        "bho-IN": "कृपया लेनदेन के UTR भा रेफरेंस नंबर बता दीं।",
        "te-IN": "దయచేసి లావాదేవీ UTR లేదా రిఫరెన్స్ నంబర్ చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে লেনদেনের UTR বা রেফারেন্স নম্বর বলুন।",
        "mr-IN": "कृपया व्यवहाराचा UTR किंवा रेफरन्स क्रमांक सांगा.",
        "en-IN": "Please share the UTR or Transaction Reference Number.",
    },
    "incident_date": {
        "hi-IN": "यह घटना या लेनदेन किस तारीख को हुआ था?",
        "bho-IN": "ई घटना भा लेनदेन कवन तारीख के भइल रहे?",
        "te-IN": "ఈ సంఘటన లేదా లావాదేవీ ఏ తేదీన జరిగింది?",
        "bn-IN": "এই ঘটনা বা লেনদেনটি কত তারিখে হয়েছিল?",
        "mr-IN": "ही घटना किंवा व्यवहार कोणत्या तारखेला झाला होता?",
        "en-IN": "On what date did the incident or transaction happen?",
    },
    "first_complaint_date": {
        "hi-IN": "आपने बैंक में पहली शिकायत किस तारीख को की थी (30 दिन के नियम के लिए)?",
        "bho-IN": "रउआ बैंक में पहिलका शिकायत कवन तारीख के कइनी (30 दिन के नियम खातिर)?",
        "te-IN": "మీరు బ్యాంకులో మొదటి ఫిర్యాదు ఏ తేదీన చేశారు (30 రోజుల నియమం కోసం)?",
        "bn-IN": "আপনি ব্যাংকে প্রথম অভিযোগ কবে করেছিলেন (৩০ দিনের নিয়মের জন্য)?",
        "mr-IN": "तुम्ही बँकेत पहिली तक्रार कोणत्या तारखेला केली होती (३० दिवसांच्या नियमासाठी)?",
        "en-IN": "When did you first complain to the bank in writing (required for RBI's 30-day rule)?",
    },
    "fraud_type": {
        "hi-IN": "यह धोखाधड़ी किस तरह से हुई (जैसे नकली OTP, फर्जी लिंक या UPI स्कैम)?",
        "bho-IN": "ई ठगी कइसे भइल (जइसे नकली OTP, फर्जी लिंक भा UPI स्कैम)?",
        "te-IN": "ఈ మోసం ఎలా జరిగింది (నకిలీ OTP, ఫిషింగ్ లింక్ లేదా QR స్కామ్)?",
        "bn-IN": "এই প্রতারণা কীভাবে হয়েছিল (যেমন ভুয়ো OTP, লিংক বা UPI স্ক্যাম)?",
        "mr-IN": "हा सायबर फ्रॉड कसा झाला (उदा. बनावट OTP, लिंक किंवा QR स्कॅम)?",
        "en-IN": "How did the cyber scam happen (e.g., OTP call, phishing link, QR scam)?",
    },
    "incident_datetime": {
        "hi-IN": "ठगी की तारीख और सही समय क्या था?",
        "bho-IN": "ठगी के तारीख आ सही समय का रहे?",
        "te-IN": "మోసం జరిగిన తేదీ మరియు ఖచ్చితమైన సమయం ఏమిటి?",
        "bn-IN": "প্রতারণার তারিখ এবং সঠিক সময় কী ছিল?",
        "mr-IN": "फसवणुकीची तारीख आणि नेमकी वेळ काय होती?",
        "en-IN": "What was the exact date and time of the scam transaction?",
    },
    "suspect_details": {
        "hi-IN": "धोखेबाज का फोन नंबर, UPI ID या खाता संख्या बताएं।",
        "bho-IN": "ठग के फोन नंबर, UPI ID भा खाता नंबर पता होखे त बताईं।",
        "te-IN": "మోసగాడి ఫోన్ నంబర్, UPI ID లేదా బ్యాంక్ ఖాతా వివరాలు తెలిస్తే చెప్పండి.",
        "bn-IN": "প্রতারকের ফোন নম্বর, UPI ID বা ব্যাংক অ্যাকাউন্ট নম্বর জানা থাকলে বলুন।",
        "mr-IN": "फसवणूक करणाऱ्याचा फोन नंबर, UPI ID किंवा खाते क्रमांक माहीत असल्यास सांगा.",
        "en-IN": "Please share the fraudster's phone number, UPI ID, or bank account if known.",
    },
    "ration_card_no": {
        "hi-IN": "कृपया अपना राशन कार्ड नंबर और प्रकार (AAY या PHH) बताएं।",
        "bho-IN": "कृपया आपन राशन कार्ड नंबर आ प्रकार (AAY भा PHH) बता दीं।",
        "te-IN": "దయచేసి మీ రేషన్ కార్డు నంబర్ మరియు రకం (AAY / PHH) చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে আপনার রেশন কার্ড নম্বর এবং ধরন (AAY বা PHH) বলুন।",
        "mr-IN": "कृपया तुमचा रेशन कार्ड क्रमांक आणि प्रकार (AAY किंवा PHH) सांगा.",
        "en-IN": "Please share your Ration Card Number and card type (AAY / PHH).",
    },
    "dealer_name": {
        "hi-IN": "राशन डीलर (कोटेदार) का नाम या दुकान संख्या बताएं।",
        "bho-IN": "राशन कोटेदार (डीलर) के नाम भा दुकान नंबर बता दीं।",
        "te-IN": "రేషన్ డీలర్ పేరు లేదా షాపు/వార్డు నంబర్ చెప్పండి.",
        "bn-IN": "রেশন ডিলারের নাম বা দোকানের নম্বর বলুন।",
        "mr-IN": "रेशन दुकानदाराचे नाव किंवा दुकान क्रमांक सांगा.",
        "en-IN": "Please share the Fair Price Shop (FPS) dealer's name or shop/ward number.",
    },
    "job_card_no": {
        "hi-IN": "कृपया अपना मनरेगा जॉब कार्ड नंबर या कार्यस्थल का नाम बताएं।",
        "bho-IN": "कृपया आपन मनरेगा जॉब कार्ड नंबर भा काम के जगह के नाम बताईं।",
        "te-IN": "దయచేసి మీ MGNREGA జాబ్ కార్డ్ నంబర్ లేదా పని ప్రదేశం పేరు చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে আপনার মনরেগা জব কার্ড নম্বর বা কাজের জায়গার নাম বলুন।",
        "mr-IN": "कृपया तुमचा मनरेगा जॉब कार्ड क्रमांक किंवा कामाच्या ठिकाणाचे नाव सांगा.",
        "en-IN": "Please share your MGNREGA Job Card Number or worksite name.",
    },
    "days_worked": {
        "hi-IN": "आपने कुल कितने दिन काम किया और किस अवधि में किया?",
        "bho-IN": "रउआ कुल केतना दिन काम कइनी आ कवन महीना में?",
        "te-IN": "మీరు మొత్తం ఎన్ని రోజులు మరియు ఏ తేదీలలో పని చేశారు?",
        "bn-IN": "আপনি মোট কত দিন এবং কোন তারিখে কাজ করেছেন?",
        "mr-IN": "तुम्ही एकूण किती दिवस आणि कोणत्या कालावधीत काम केले?",
        "en-IN": "How many days did you work, and during which dates?",
    },
    "employer_name": {
        "hi-IN": "ग्राम पंचायत, ठेकेदार या नियोक्ता का नाम बताएं।",
        "bho-IN": "ग्राम पंचायत, ठेकेदार भा काम देवे वाला के नाम बताईं।",
        "te-IN": "గ్రామ పంచాయతీ, కాంట్రాక్టర్ లేదా యజమాని పేరు చెప్పండి.",
        "bn-IN": "গ্রাম পঞ্চায়েত, ঠিকাদার বা নিয়োগকর্তার নাম বলুন।",
        "mr-IN": "ग्रामपंचायत, कंत्राटदार किंवा मालकाचे नाव सांगा.",
        "en-IN": "Please share the Gram Panchayat, employer, or contractor name.",
    },
    "police_station": {
        "hi-IN": "किस पुलिस थाने ने आपकी FIR लिखने से मना किया?",
        "bho-IN": "कवन पुलिस थाना राउर FIR लिखे से मना कइलस?",
        "te-IN": "ఏ పోలీస్ స్టేషన్ మీ FIR నమోదు చేయడానికి నిరాకరించింది?",
        "bn-IN": "কোন পুলিশ থানা আপনার FIR নিতে অস্বীকার করেছে?",
        "mr-IN": "कोणत्या पोलीस ठाण्याने तुमची FIR नोंदवून घेण्यास नकार दिला?",
        "en-IN": "Which Police Station (Thana) refused to register your FIR?",
    },
    "refusal_date": {
        "hi-IN": "थाने ने FIR लिखने से किस तारीख को मना किया?",
        "bho-IN": "थाना कवन तारीख के FIR लिखे से मना कइलस?",
        "te-IN": "పోలీస్ స్టేషన్ FIR నమోదు చేయడానికి ఏ తేదీన నిరాకరించింది?",
        "bn-IN": "থানা কত তারিখে FIR নিতে অস্বীকার করেছিল?",
        "mr-IN": "पोलीस ठाण्याने कोणत्या तारखेला FIR नोंदवण्यास नकार दिला?",
        "en-IN": "On what date did the police station refuse to register the FIR?",
    },
    "accused_details": {
        "hi-IN": "यदि आरोपी का नाम या विवरण पता हो तो बताएं।",
        "bho-IN": "अगर आरोपी के नाम भा जानकारी पता होखे त बताईं।",
        "te-IN": "నిందితుడి పేరు లేదా వివరాలు తెలిస్తే చెప్పండి.",
        "bn-IN": "অভিযুক্তের নাম বা বিবরণ জানা থাকলে বলুন।",
        "mr-IN": "आरोपीचे नाव किंवा माहिती असल्यास सांगा.",
        "en-IN": "Please share the accused person's name or details, if known.",
    },
    "hospital_name": {
        "hi-IN": "अस्पताल का नाम और शहर बताएं जहाँ अधिक पैसे लिए गए या इलाज से मना किया गया।",
        "bho-IN": "अस्पताल के नाम आ शहर बताईं जहाँ बेसी पइसा लिहल गइल भा इलाज से मना भइल।",
        "te-IN": "అధిక ఛార్జీలు వసూలు చేసిన లేదా చికిత్స నిరాకరించిన ఆసుపత్రి పేరు మరియు నగరం చెప్పండి.",
        "bn-IN": "যে হাসপাতালে বেশি টাকা নেওয়া হয়েছে বা চিকিৎসা দেওয়া হয়নি তার নাম ও শহর বলুন।",
        "mr-IN": "जास्त पैसे आकारलेल्या किंवा उपचार नाकारलेल्या रुग्णालयाचे नाव आणि शहर सांगा.",
        "en-IN": "What is the name and city of the hospital?",
    },
    "pmjay_id": {
        "hi-IN": "कृपया अपना आयुष्मान भारत (PM-JAY) कार्ड नंबर बताएं।",
        "bho-IN": "कृपया आपन आयुष्मान भारत (PM-JAY) कार्ड नंबर बताईं।",
        "te-IN": "దయచేసి మీ ఆయుష్మాన్ భారత్ (PM-JAY) కార్డ్ నంబర్ చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে আপনার আয়ুষ্মান ভারত (PM-JAY) কার্ড নম্বর বলুন।",
        "mr-IN": "कृपया तुमचा आयुष्मान भारत (PM-JAY) कार्ड क्रमांक सांगा.",
        "en-IN": "Please share your Ayushman Bharat / PM-JAY ID number.",
    },
    "certificate_type": {
        "hi-IN": "आप किस प्रमाण पत्र या सेवा (जाति, आय, निवास, दाखिल-खारिज) के लिए आवेदन कर चुके हैं?",
        "bho-IN": "रउआ कवन प्रमाण पत्र (जाति, आय, निवास भा दाखिल-खारिज) खातिर आवेदन कइले बानी?",
        "te-IN": "మీరు ఏ సర్టిఫికేట్ లేదా సేవ (కుల, ఆదాయ, నివాస లేదా మ్యుటేషన్) కోసం దరఖాస్తు చేశారు?",
        "bn-IN": "আপনি কোন শংসাপত্র বা পরিষেবার (জাতি, আয়, বসবাস বা মিউটেশন) জন্য আবেদন করেছেন?",
        "mr-IN": "तुम्ही कोणत्या प्रमाणपत्रासाठी (जात, उत्पन्न, रहिवासी किंवा फेरफार) अर्ज केला आहे?",
        "en-IN": "Which certificate or service is delayed (Caste, Income, Domicile, or Land Mutation)?",
    },
    "application_no": {
        "hi-IN": "कृपया आवेदन या पावती (Acknowledgement) संख्या बताएं।",
        "bho-IN": "कृपया आवेदन भा रसीद (Acknowledgement) नंबर बताईं।",
        "te-IN": "దయచేసి మీ అప్లికేషన్ లేదా అక్నాలెడ్జ్‌మెంట్ నంబర్ చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে আপনার আবেদন বা অ্যাকনলেজমেন্ট নম্বর বলুন।",
        "mr-IN": "कृपया तुमचा अर्ज किंवा पावती (Acknowledgement) क्रमांक सांगा.",
        "en-IN": "Please share your Application or Acknowledgement Number.",
    },
    "consumer_no": {
        "hi-IN": "कृपया बिजली बिल पर लिखा Consumer / CA नंबर बताएं।",
        "bho-IN": "कृपया बिजली बिल पर लिखल Consumer / CA नंबर बताईं।",
        "te-IN": "దయచేసి కరెంట్ బిల్లుపై ఉన్న Consumer / CA నంబర్ చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে বিদ্যুৎ বিলের উপর থাকা Consumer / CA নম্বর বলুন।",
        "mr-IN": "कृपया वीज बिलावरील Consumer / CA क्रमांक सांगा.",
        "en-IN": "Please share your Electricity Consumer / CA Number.",
    },
    "company_name": {
        "hi-IN": "कृपया कंपनी, दुकान या वेबसाइट का नाम बताएं।",
        "bho-IN": "कृपया कंपनी, दुकान भा वेबसाइट के नाम बताईं।",
        "te-IN": "దయచేసి కంపెనీ, దుకాణం లేదా వెబ్‌সাইట్ పేరు చెప్పండి.",
        "bn-IN": "অনুগ্রহ করে কোম্পানি, দোকান বা ওয়েবসাইটের নাম বলুন।",
        "mr-IN": "कृपया कंपनी, दुकान किंवा वेबसाइटचे नाव सांगा.",
        "en-IN": "Please share the seller, brand, or company name.",
    },
    "target_authority": {
        "hi-IN": "आप किस सरकारी कार्यालय या विभाग (PIO) से जानकारी चाहते हैं?",
        "bho-IN": "रउआ कवन सरकारी दफ्तर भा विभाग (PIO) से जानकारी चाहत बानी?",
        "te-IN": "మీరు ఏ ప్రభుత్వ కార్యాలయం లేదా విభాగం (PIO) నుండి సమాచారం కోరుతున్నారు?",
        "bn-IN": "আপনি কোন সরকারি দপ্তর বা বিভাগ (PIO) থেকে তথ্য চান?",
        "mr-IN": "तुम्हाला कोणत्या सरकारी कार्यालयाकडून किंवा विभागाकडून (PIO) माहिती हवी आहे?",
        "en-IN": "Which public authority or office do you want to file the RTI with?",
    },
    "pension_id": {
        "hi-IN": "यदि पेंशन आईडी (Beneficiary ID) पता हो तो बताएं।",
        "bho-IN": "अगर पेंशन आईडी (Beneficiary ID) पता होखे त बताईं।",
        "te-IN": "పెన్షన్ లేదా లబ్ధిదారుని ID తెలిస్తే చెప్పండి.",
        "bn-IN": "পেনশন বা বেনিফিশিয়ারি আইডি জানা থাকলে বলুন।",
        "mr-IN": "पेन्शन किंवा लाभार्थी क्रमांक माहीत असल्यास सांगा.",
        "en-IN": "Please share your Pension / Beneficiary ID if available.",
    },
}


def _get_field_prompt(field_key: str, language: str, fallback_label: str) -> str:
    prompts = FIELD_VOICE_PROMPTS.get(field_key, {})
    if language in prompts:
        return prompts[language]
    if "hi-IN" in prompts and language == "bho-IN":
        return prompts["hi-IN"]
    if "bn-IN" in prompts and language == "as-IN":
        return prompts["bn-IN"]
    if "en-IN" in prompts:
        return prompts["en-IN"]
    lang_cfg = LANGUAGE_PROMPTS.get(language, LANGUAGE_PROMPTS["en-IN"])
    return f"{lang_cfg['ask_default']} {fallback_label}"


def _get_field_prompt_en(field_key: str, fallback_label: str) -> str:
    prompts = FIELD_VOICE_PROMPTS.get(field_key, {})
    if "en-IN" in prompts:
        return prompts["en-IN"]
    return f"Please share: {fallback_label}"


def _extract_age(text: str) -> str | None:
    patterns = (
        r"(?:age(?:\s+is)?[:\s-]*|aged\s+)(\d{1,3})\b",
        r"(?:my\s+age\s+is|i\s+am|meri\s+umar|meri\s+umr|umar|umr|उम्र|आयु|वय|వయస్సు|বয়স)\s*[:\s-]*(\d{1,3})\b",
        r"\b(\d{1,3})\s*(?:years?\s*old|yrs?\s*old|years?|yrs?|saal|sal|साल|वर्ष|वर्षीय|సంవత్సరాలు|বছর)\b",
    )
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                val = int(m.group(1))
            except ValueError:
                continue
            if 1 <= val <= 120:
                return str(val)
    return None


def _extract_amount(text: str) -> str | None:
    m = re.search(r"(?:₹|rs\.?|inr|rupees?)\s*([\d,]+)", text, re.IGNORECASE)
    if m:
        return f"₹{m.group(1)}"
    m2 = re.search(r"([\d,]+)\s*(?:rupees|rs|रुपये|रुपए|रुपया)", text, re.IGNORECASE)
    return f"₹{m2.group(1)}" if m2 else None


def _extract_duration(text: str) -> str | None:
    m = re.search(
        r"(\d+\s*(?:days?|weeks?|months?|years?|दिन|दिनों|हफ्ते|महीने|महीनों|साल|రోజులు|నెలలు|দিন|মাস|दिवस|महिन्यांपासून))",
        text,
        re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def _extract_location(text: str) -> str | None:
    cleaned = _clean_civic_transcript(text)
    # 1. Explicit "Ward No. 14[, Locality[, City]]" or "<Locality> Ward [No. 14]"
    m_ward = re.search(
        r"(?:\b([A-Za-z][A-Za-z.\s]{1,28}?)\s+)?\bward\s*(?:no\.?|number|#)?\s*(\d+)(?:\s*(?:,|\bin\b|\bat\b)?\s*([A-Za-z][A-Za-z.\s]{1,35}?))?(?=\s*(?:,|\b(?:mein|me|se|ko|ki|ka|for|since|is|hai|water|paani|pani|complaint|problem|lodge|nahi)\b|$))",
        cleaned,
        re.IGNORECASE,
    )
    if m_ward:
        pre = (m_ward.group(1) or "").strip(" ,.")
        num = m_ward.group(2).strip()
        post = (m_ward.group(3) or "").strip(" ,.")
        stop_words = {
            "my", "in", "at", "from", "the", "this", "that", "our", "hamara", "mera",
            "mere", "is", "hai", "and", "of", "mein", "me", "se", "ko", "ki", "ka",
        }
        pre_words = [w for w in pre.lower().split() if w]
        post_words = [w for w in post.lower().split() if w]
        if (
            pre
            and pre.lower() not in stop_words
            and not any(w in ("paani", "water", "complaint", "problem", "lodge", "in", "from") for w in pre_words)
        ):
            base = f"Ward No. {num}, {pre.title()}"
        else:
            base = f"Ward No. {num}"
        if (
            post
            and post.lower() not in stop_words
            and not any(w in ("paani", "water", "complaint", "problem", "lodge", "nahi", "days", "months", "weeks", "mein", "se") for w in post_words)
        ):
            return f"{base}, {post.title()}"
        return base

    m_named_ward = re.search(
        r"\b([A-Za-z][A-Za-z.\s]{2,30}?)\s+ward\b",
        cleaned,
        re.IGNORECASE,
    )
    if m_named_ward:
        cand = m_named_ward.group(1).strip(" ,.")
        if cand.lower() not in {"my", "the", "this", "that", "our", "in", "at", "from", "which", "your"}:
            return f"{cand.title()} Ward"

    m = re.search(
        r"(?:sector\s*(?:no\.?|number|#)?\s*\d+(?:\s*,\s*[A-Za-z][A-Za-z\s]{1,25})?|block\s*[A-Za-z0-9]+(?:\s*,\s*[A-Za-z][A-Za-z\s]{1,25})?|district\s*[A-Za-z][A-Za-z\s]{1,25})",
        cleaned,
        re.IGNORECASE,
    )
    if m:
        return m.group(0).strip(" ,.")
    m_zila = re.search(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:zile|jile|district)\b(?:.*?\b([A-Z][a-z]+)\s+panchayat\b)?",
        cleaned,
        re.IGNORECASE,
    )
    if m_zila:
        if m_zila.group(2):
            return f"{m_zila.group(2).strip()} Panchayat, {m_zila.group(1).strip()}"
        return m_zila.group(1).strip()
    m_post = re.search(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:se|mein|me)\b",
        cleaned,
    )
    if m_post:
        val = m_post.group(1).strip()
        if val.lower() not in {"main", "mere", "hum", "ham", "kaam", "paisa", "thana", "din", "mahine"}:
            return val
    m2 = re.search(
        r"\b(?:from|in|at|se)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
        cleaned,
    )
    if m2:
        val = m2.group(1).strip()
        if val.lower() not in {
            "india",
            "sir",
            "madam",
            "please",
            "bank",
            "police",
            "upi",
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
        }:
            return val
    return None


_VAGUE_LOCATIONS = {
    "my area", "mere area", "area", "my locality", "mere locality", "locality",
    "here", "there", "yahan", "wahan", "idhar", "udhar", "hamare yahan",
    "humare yahan", "my place", "nearby", "local", "ilaka", "my ilaka",
    "मेरे एरिया", "मेरा एरिया", "मेरे क्षेत्र", "हमारे यहां", "यहाँ", "यहां",
    "मेरा इलाका", "मेरे लोकालटी", "मेरे लोकैलिटी",
}


def _is_vague_location(val: str | None) -> bool:
    if not val:
        return True
    norm = " ".join(val.strip().lower().split())
    return (
        norm in _VAGUE_LOCATIONS
        or norm.startswith("mere area")
        or norm.startswith("my area")
        or norm.startswith("mere locality")
        or norm.startswith("my locality")
    )


def _extract_name(text: str) -> str | None:
    patterns = [
        r"(?:my\s+name\s*(?:is|'s)|name\s+is|myself|i\s+am|i'm|this\s+is|call\s+me)\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,3})",
        r"(?:mera\s+naam|mor\s+naam|naam)\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,3}?)\s+(?:hai|h\b)",
        r"(?:^|[.!?]\s*)main\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)(?=\s*[,]|(?:\s+[A-Z][a-z]+\s+(?:se|zile|jile)))",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            candidate = m.group(1).strip(" .,-!?")
            if candidate and candidate.lower() not in {"hai", "hoon", "hu", "from", "speaking", "ward", "sector", "is"}:
                return candidate.title() if candidate.isascii() and candidate.islower() else candidate
    return None


def _extract_utr(text: str) -> str | None:
    m = re.search(
        r"(?:utr|ref(?:erence)?(?:\s*no\.?)?|txn(?:\s*id)?|transaction\s*id)[:\s#-]*([A-Za-z0-9]{8,24})",
        text,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    m2 = re.search(r"\b(\d{12,22})\b", text)
    return m2.group(1) if m2 else None


def _extract_date(text: str) -> str | None:
    m = re.search(
        r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:\s+\d{4})?)\b",
        text,
        re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def _extract_bank_name(text: str) -> str | None:
    banks = [
        "State Bank of India",
        "SBI",
        "HDFC",
        "ICICI",
        "PNB",
        "Punjab National Bank",
        "Axis Bank",
        "Bank of Baroda",
        "BOB",
        "Canara Bank",
        "Union Bank",
        "Kotak",
        "Paytm",
        "PhonePe",
        "Google Pay",
        "GPay",
        "Bajaj Finserv",
    ]
    lowered = text.lower()
    for b in banks:
        if b.lower() in lowered:
            return b
    return None


def _extract_police_station(text: str) -> str | None:
    m = re.search(
        r"([A-Za-z\s]{3,28}\s+(?:police station|thana|ps))\b",
        text,
        re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def _extract_hospital(text: str) -> str | None:
    m = re.search(r"([A-Za-z\s]{3,35}\s+hospital)\b", text, re.IGNORECASE)
    return m.group(1).strip() if m else None


def _extract_application_no(text: str) -> str | None:
    m = re.search(
        r"(?:application|ack(?:nowledgement)?|app|job card|ration card|consumer|ca|pmjay)\s*(?:no\.?|number|id)?[:\s#-]*([A-Z0-9/-]{6,25})",
        text,
        re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def _extract_certificate_type(text: str) -> str | None:
    certs = [
        ("Caste Certificate", ("caste", "jati", "जाति")),
        ("Income Certificate", ("income", "aay", "आय")),
        ("Domicile / Residence Certificate", ("domicile", "residence", "niwas", "निवास")),
        ("Land Mutation (Dakhil-Kharij)", ("mutation", "dakhil", "दाखिल")),
    ]
    lowered = text.lower()
    for label, terms in certs:
        if any(t in lowered for t in terms):
            return label
    return None


def _extract_fraud_type(text: str) -> str | None:
    lowered = text.lower()
    if any(k in lowered for k in ("phishing", "fake link", "apk", "link")):
        if "kyc" in lowered or "otp" in lowered:
            return "Fake KYC / OTP Phishing Link Fraud"
        return "Phishing Link / Malicious APK Fraud"
    if "kyc" in lowered or "otp" in lowered:
        return "Fake KYC / OTP Impersonation Scam"
    if "qr" in lowered:
        return "UPI QR Code Fraud"
    if any(k in lowered for k in ("scam", "fraud", "thagi", "dhokha", "cheated", "stolen")):
        return "Online Financial / UPI Fraud"
    return None


def _extract_incident_datetime(text: str) -> str | None:
    m = re.search(
        r"\b((?:today|yesterday|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:\s+\d{4})?|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\s+(?:at\s+)?\d{1,2}:\d{2}\s*(?:am|pm)?)\b",
        text,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    return None


def _extract_first_complaint_date(text: str) -> str | None:
    m = re.search(
        r"(?:complained|complaint|reported|written).*?\bon\s+(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:\s+\d{4})?)\b",
        text,
        re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def _extract_days_worked(text: str) -> str | None:
    m = re.search(r"\b(\d+\s*(?:days?|din|दिन|दिवस))\s+(?:kaam|work|worked)\b", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"\b(?:worked|kaam kiya)\s+(?:for\s+)?(\d+\s*(?:days?|din|दिन))\b", text, re.IGNORECASE)
    return m2.group(1).strip() if m2 else None


def _extract_employer_name(text: str) -> str | None:
    m = re.search(
        r"\b(Gram\s+(?:Pradhan|Panchayat(?:\s+[A-Z][a-z]+)?)|Contractor\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
        text,
        re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


_NUMBER_WORDS: dict[str, int] = {
    "one": 1, "ek": 1, "एक": 1,
    "two": 2, "do": 2, "दो": 2,
    "three": 3, "teen": 3, "तीन": 3,
    "four": 4, "chaar": 4, "char": 4, "चार": 4,
    "five": 5, "paanch": 5, "panch": 5, "पांच": 5, "पाँच": 5,
    "six": 6, "chhah": 6, "che": 6, "छह": 6,
    "seven": 7, "saat": 7, "सात": 7,
    "eight": 8, "aath": 8, "आठ": 8,
    "nine": 9, "nau": 9, "नौ": 9,
    "ten": 10, "das": 10, "दस": 10,
    "fifteen": 15, "pandrah": 15, "पंद्रह": 15,
    "twenty": 20, "bees": 20, "बीस": 20,
    "thirty": 30, "tees": 30, "तीस": 30,
}


def _resolve_relative_dates(
    text: str,
    ref_date: datetime | None = None,
    include_durations: bool = False,
) -> list[str]:
    """Convert mixed-language relative event phrases (e.g., 'yesterday', '3 days ago') to calendar dates."""
    now = ref_date or datetime.now()
    lowered = text.lower()
    resolved: list[str] = []

    if re.search(r"\b(yesterday|kal|बीते कल|कल)\b", lowered):
        dt = now - timedelta(days=1)
        resolved.append(dt.strftime("%d %B %Y") + " (approx. yesterday)")
    elif re.search(r"\b(today|aaj|आज)\b", lowered):
        resolved.append(now.strftime("%d %B %Y") + " (today)")

    num_alts = "|".join(re.escape(k) for k in _NUMBER_WORDS)
    suffix_pat = (
        r"(?:ago|pehle|pahle|se|back|पहले|से|पूर्व)?"
        if include_durations
        else r"(?:ago|pehle|pahle|back|पहले|पूर्व)"
    )
    pattern = (
        rf"\b(\d+|{num_alts})\s*"
        r"(days?|din|दिन|दिनों|weeks?|hafte|हफ्ते|हफ्तों|months?|mahine|mahino|महीने|महीनों|years?|saal|साल)"
        rf"\s*{suffix_pat}\b"
    )
    for m in re.finditer(pattern, lowered, re.IGNORECASE):
        raw_num = m.group(1).lower()
        count = int(raw_num) if raw_num.isdigit() else _NUMBER_WORDS.get(raw_num, 0)
        if count <= 0:
            continue
        unit = m.group(2).lower()
        if any(u in unit for u in ("day", "din", "दिन")):
            delta = timedelta(days=count)
        elif any(u in unit for u in ("week", "haft", "हफ्त")):
            delta = timedelta(weeks=count)
        elif any(u in unit for u in ("month", "mahin", "महीन")):
            delta = timedelta(days=count * 30)
        else:
            delta = timedelta(days=count * 365)
        dt = now - delta
        formatted = f"{dt.strftime('%d %B %Y')} (since {count} {unit})"
        if formatted not in resolved:
            resolved.append(formatted)

    return resolved


def _clean_civic_transcript(text: str) -> str:
    """Normalize common Indian-accent ASR confusions in civic terms & addresses."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return ""
    cleaned = re.sub(
        r"\b(?:vod|voad|vaad|waad|word)\s*(?:no\.?|number|num|#)?\s*(\d+)\b",
        r"Ward No. \1",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\bward\s*(?:no\.?|number|num|#)\s*(\d+)\b",
        r"Ward No. \1",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"(?:वॉड|वाड|वॉर्ड)\s*(?:नंबर|नं\.?|संख्या)?\s*(\d+)",
        r"वार्ड नंबर \1",
        cleaned,
    )
    return cleaned


def _extract_local_fields(text: str) -> dict[str, str]:
    extracted: dict[str, str] = {}
    extractors = {
        "complainant_name": _extract_name,
        "age": _extract_age,
        "location": _extract_location,
        "duration": _extract_duration,
        "amount": _extract_amount,
        "utr_number": _extract_utr,
        "incident_date": _extract_date,
        "first_complaint_date": _extract_first_complaint_date,
        "incident_datetime": _extract_incident_datetime,
        "fraud_type": _extract_fraud_type,
        "bank_name": _extract_bank_name,
        "police_station": _extract_police_station,
        "hospital_name": _extract_hospital,
        "certificate_type": _extract_certificate_type,
        "days_worked": _extract_days_worked,
        "employer_name": _extract_employer_name,
    }
    for key, fn in extractors.items():
        val = fn(text)
        if val:
            extracted[key] = val

    app_id = _extract_application_no(text)
    if app_id:
        lowered = text.lower()
        if "ration" in lowered:
            extracted["ration_card_no"] = app_id
        elif "job card" in lowered or "mgnrega" in lowered or "nrega" in lowered:
            extracted["job_card_no"] = app_id
        elif "pmjay" in lowered or "ayushman" in lowered:
            extracted["pmjay_id"] = app_id
        elif "consumer" in lowered or "meter" in lowered or "bijli" in lowered:
            extracted["consumer_no"] = app_id
        else:
            extracted["application_no"] = app_id

    return extracted


_GEMINI_COOLDOWN_UNTIL: float = 0.0
_GEMINI_COOLDOWN_SECONDS = 120.0


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, stripping optional <think> blocks or code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("No valid JSON object in LLM response")


def _call_openai_compat_llm(
    url: str,
    model: str,
    headers: dict[str, str],
    messages: list[dict[str, str]],
    engine_name: str,
    timeout: int = 12,
    extra_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call an OpenAI-compatible Chat Completions endpoint and parse structured JSON."""
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.15,
        "response_format": {"type": "json_object"},
        "messages": messages,
    }
    if extra_payload:
        payload.update(extra_payload)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        raw = str(data["choices"][0]["message"]["content"] or "")
        parsed = _extract_json_object(raw)
        parsed["_engine"] = engine_name
        return parsed


def _call_sarvam_llm(prompt: str, sarvam_key: str) -> dict[str, Any] | None:
    """Call Sarvam AI Chat Completions (sarvam-105b) for Indic language recognition & reasoning."""
    model = os.getenv("SARVAM_MODEL", "").strip() or "sarvam-105b"
    extra: dict[str, Any] = {"max_tokens": 2400}
    if "105b" in model:
        effort = os.getenv("SARVAM_REASONING_EFFORT", "").strip()
        extra["reasoning_effort"] = effort if effort else None
    return _call_openai_compat_llm(
        url="https://api.sarvam.ai/v1/chat/completions",
        model=model,
        headers={
            "Content-Type": "application/json",
            "api-subscription-key": sarvam_key,
            "User-Agent": "NyayaDoot/0.4",
        },
        messages=[
            {
                "role": "system",
                "content": (
                    "You are NyayaDoot, an empathetic Indian civic and legal voice assistant. "
                    "Accurately detect the citizen's language (including Romanized or code-mixed Indian languages), "
                    "respond warmly in that language, and return ONLY valid JSON matching the requested schema."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        engine_name="sarvam",
        timeout=25,
        extra_payload=extra,
    )


def _call_groq_llm(prompt: str, groq_key: str) -> dict[str, Any] | None:
    """Call Groq's OpenAI-compatible Chat Completions endpoint for structured JSON extraction."""
    model = os.getenv("GROQ_MODEL", "").strip() or "llama-3.3-70b-versatile"
    return _call_openai_compat_llm(
        url="https://api.groq.com/openai/v1/chat/completions",
        model=model,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {groq_key}",
            "User-Agent": "NyayaDoot/0.4",
        },
        messages=[{"role": "user", "content": prompt}],
        engine_name="groq",
        timeout=10,
    )


def _get_llm_provider_order(include_cooldown: bool = True) -> list[str]:
    """Resolve ordered LLM providers honoring LLM_PROVIDER and prioritizing Sarvam when configured."""
    sarvam_key = _clean_api_key("SARVAM_API_KEY")
    groq_key = _clean_api_key("GROQ_API_KEY")
    gemini_key = _clean_api_key("GEMINI_API_KEY")
    openai_key = _clean_api_key("OPENAI_API_KEY")
    preferred = os.getenv("LLM_PROVIDER", "").strip().lower()

    gemini_ready = bool(gemini_key) and (
        not include_cooldown or time.monotonic() >= _GEMINI_COOLDOWN_UNTIL
    )
    available: dict[str, bool] = {
        "sarvam": bool(sarvam_key),
        "gemini": gemini_ready,
        "groq": bool(groq_key),
        "openai": bool(openai_key),
    }

    providers: list[str] = []
    if preferred in available and available[preferred]:
        providers.append(preferred)
    for name in ("sarvam", "gemini", "groq", "openai"):
        if available[name] and name not in providers:
            providers.append(name)
    return providers


def get_active_providers() -> dict[str, str]:
    """Return active primary LLM and STT provider names for diagnostics."""
    llm_order = _get_llm_provider_order(include_cooldown=False)
    if _clean_api_key("SARVAM_API_KEY"):
        stt = "sarvam"
    elif _clean_api_key("GROQ_API_KEY"):
        stt = "groq"
    elif _clean_api_key("OPENAI_API_KEY"):
        stt = "openai"
    elif _clean_api_key("GEMINI_API_KEY"):
        stt = "gemini"
    else:
        stt = "browser"
    return {
        "llm": llm_order[0] if llm_order else "local-verified-kb",
        "stt": stt,
    }


def _call_llm_json(
    prompt: str,
    validator: Any | None = None,
) -> dict[str, Any] | None:
    """Call configured LLM (Sarvam -> Gemini -> Groq -> OpenAI) with automatic failover & cooldown."""
    global _GEMINI_COOLDOWN_UNTIL
    sarvam_key = _clean_api_key("SARVAM_API_KEY")
    groq_key = _clean_api_key("GROQ_API_KEY")
    gemini_key = _clean_api_key("GEMINI_API_KEY")
    openai_key = _clean_api_key("OPENAI_API_KEY")

    providers = _get_llm_provider_order(include_cooldown=True)
    if not providers:
        return None

    gemini_failed = bool(gemini_key) and time.monotonic() < _GEMINI_COOLDOWN_UNTIL

    for provider in providers:
        try:
            parsed: dict[str, Any] | None = None
            if provider == "sarvam":
                parsed = _call_sarvam_llm(prompt, sarvam_key)
            elif provider == "groq":
                parsed = _call_groq_llm(prompt, groq_key)
            elif provider == "gemini":
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.5-flash:generateContent?key={gemini_key}"
                )
                body = json.dumps(
                    {
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
                    }
                ).encode("utf-8")
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=8) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    raw = data["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = _extract_json_object(raw)
                    parsed["_engine"] = "gemini"
            elif provider == "openai":
                parsed = _call_openai_compat_llm(
                    url="https://api.openai.com/v1/chat/completions",
                    model="gpt-4o-mini",
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {openai_key}",
                    },
                    messages=[{"role": "user", "content": prompt}],
                    engine_name="openai",
                    timeout=8,
                )

            if not parsed or (validator and not validator(parsed)):
                raise ValueError(f"Invalid payload from {provider}")
            if provider != "gemini" and gemini_failed:
                parsed["_fallback_from"] = "gemini"
            return parsed
        except _HTTP_CALL_EXCEPTIONS as exc:
            _log_provider_error(f"llm:{provider}", exc)
            if provider == "gemini":
                gemini_failed = True
                _GEMINI_COOLDOWN_UNTIL = time.monotonic() + _GEMINI_COOLDOWN_SECONDS
            continue

    return None


def _try_llm_extract(
    text: str,
    language: str,
    selected_department_id: str | None = None,
    field_values: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Optionally call Groq, Gemini, or OpenAI REST API if keys exist; return None on any failure."""
    dept_catalog = [
        {
            "id": d["id"],
            "name": d["name"],
            "short_title": d.get("short_title", d["name"]),
            "description": d.get("description", ""),
            "category": d["category"],
            "required_fields": [
                {"key": rf["key"], "label": rf["label"]}
                for rf in d.get("required_fields", [])
                if not rf.get("optional_for_prompt")
            ],
        }
        for d in [*DEPARTMENTS, GENERAL_LEGAL_DEPT]
    ]
    supported_list = ", ".join(SUPPORTED_LANGUAGE_CODES)
    lang_instruction = (
        f"auto-detect from the user narrative (must return one of: {supported_list}; detect Romanized/code-mixed Indian languages accurately)"
        if language == "auto"
        else language
    )
    confirmed_facts = {
        k: v.strip()
        for k, v in (field_values or {}).items()
        if isinstance(v, str) and v.strip()
    }
    prompt = (
        "You are NyayaDoot, a general-purpose Indian civic & legal grievance classifier and structured extractor.\n"
        "Classify the user's grievance into ONE department_id from the list below. Use one of the 12 specialized departments when it clearly fits; "
        "for ANY OTHER legal, civil, criminal, tenancy/landlord, private employment/salary, property/encroachment, cheque bounce, builder/RERA, "
        "road/pothole, pure stormwater/rainwater accumulation, traffic, tax, education, family, or statutory complaint, use 'dept_general_legal' and fill custom_routing.\n"
        "Domain boundary rules:\n"
        "- 'dept_municipal_water' is ONLY for drinking water supply, leaking water pipes, sewage/blocked drains, or garbage/sanitation — NEVER assign exposed electrical wires, damaged electric poles, streetlights, or potholes to 'dept_municipal_water'.\n"
        "- Exposed electrical wires, damaged electric poles, burnt transformers, streetlights, and power outages belong to 'dept_electricity'.\n"
        "- Pure stagnant rainwater / stormwater drainage without drinking-water pipe or municipal sewer mention belongs to 'dept_general_legal' (Municipal Stormwater / ULB Engineering).\n"
        "- If outdoor dirty water or water accumulation is ambiguous (unclear whether leaking supply pipe / blocked municipal sewer vs road/stormwater or neighbour nuisance), set confidence <= 0.56 and populate alternate_department_ids (['dept_municipal_water', 'dept_general_legal']).\n"
        "Never invent portal URLs, official phone numbers, or unregistered authorities; NyayaDoot resolves authorities and official URLs deterministically.\n"
        f"Hierarchical Taxonomy Categories: {json.dumps(prompt_taxonomy_catalog(), ensure_ascii=False)}\n"
        f"Legacy Departments: {json.dumps(dept_catalog, ensure_ascii=False)}\n"
        f"Language code: {lang_instruction}\n"
        f"Forced department_id (if user already tapped): {selected_department_id or 'None'}\n"
        f"Already confirmed facts from citizen (incorporate directly and do not re-ask): {json.dumps(confirmed_facts, ensure_ascii=False)}\n"
        f"User narrative: {text}\n\n"
        "Return ONLY valid JSON with keys:\n"
        f"- detected_language (one of {supported_list} matching the user's narrative)\n"
        "- category_id (string from Hierarchical Taxonomy Categories)\n"
        "- issue_type_id (matching issue_types[].id inside that category, or null)\n"
        "- department_id (matching legacy_department_id from list, including 'dept_general_legal' for general legal cases)\n"
        "- classification_confidence (float 0.0-1.0)\n"
        "- confidence (float 0.0-1.0)\n"
        "- alternate_category_ids (array of up to 2 plausible category_ids if ambiguous)\n"
        "- alternate_department_ids (array of up to 2 plausible legacy IDs if ambiguous)\n"
        "- location_details (object {state, district, municipality, ward, road_ownership} extracted strictly from text; null for unknown fields)\n"
        "- extracted_fields (object of string key-value facts found ONLY in user text; never invent values; include opposite_party/reference_no if stated)\n"
        "- custom_routing (if department_id=='dept_general_legal' and category_id=='cat_general_legal': object with authority_name, addressee_title, portal_name, portal_url, escalation_authority, helpline_number, helpline_label, sla_days, attachments [array], applicable_laws [array of {act, section, summary, verified_source}], else null)\n"
        "- plain_summary (2 concise sentences in user's language summarizing what they reported)\n"
        "- english_summary (2 concise sentences in English summarizing the grievance and category)\n"
        "- formal_subject (concise formal subject line in English tailored to the exact legal issue)\n"
        "- formal_narrative (clear, formal English statement of facts based strictly on user text and confirmed facts)\n"
        "- formal_relief (concise formal English prayer/relief sought tailored to the legal issue)\n"
        "- missing_field_questions (array of objects {field_key, question_in_user_language, question_in_english} for "
        "MANDATORY fields absent from user text and already confirmed facts; "
        "phrase warmly as a trusted local helper; max 2 questions; [] if all present)\n"
    )
    return _call_llm_json(
        prompt,
        validator=lambda p: bool(get_department_by_id(p.get("department_id")) or get_category_by_id(p.get("category_id"))),
    )


def _strip_field_filler_local(field_key: str, spoken: str) -> str:
    """Deterministic fallback to strip conversational filler from a single-field spoken answer."""
    cleaned = _clean_civic_transcript(spoken).strip("।.,!? ")
    if not cleaned:
        return ""

    if field_key == "age":
        age = _extract_age(cleaned)
        if age:
            return age
        if cleaned.isdigit() and 1 <= int(cleaned) <= 120:
            return cleaned
        m_num = re.search(r"\b(\d{1,3})\b", cleaned)
        if m_num and len(cleaned.split()) <= 5:
            val = int(m_num.group(1))
            if 1 <= val <= 120:
                return str(val)
        return ""
    elif field_key == "complainant_name":
        trimmed = re.sub(
            r"^(?:(?:yes|yeah|ok|okay|hello|hi|namaste|ji|sir|madam|well|actually|haan|जी|हाँ|हां|नमस्ते)[,\s]+)+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        for pat in (
            r"^(?:मेरा\s+नाम|मोर\s+नाम|नाम\s+है|नाम|माई\s+नेम\s+(?:इज़|इज)|माझं\s+नाव|माझे\s+नाव|আমার\s+নাম|నా\s+పేరు|என்\s+பெயர்|ನನ್ನ\s+ಹೆಸರು|എന്റെ\s+പേര്|મારું\s+નામ|ਮੇਰਾ\s+ਨਾਮ)\s+(.+?)\s*(?:है|हूँ|हूं|बा|आहे|আছে|అండి|హై|जी)?$",
            r"^(?:mera\s+naam|mor\s+naam|naam|my\s+name\s*(?:is|'s)|name\s+is|myself|i\s+am|this\s+is|i'm|it\s+is|it's|call\s+me)\s+(.+?)(?:\s+(?:hai|hoon|hu|ba|ji|sir|madam))?$",
        ):
            m = re.match(pat, trimmed, re.IGNORECASE)
            if m and m.group(1).strip():
                val = m.group(1).strip("।.,!? ")
                return val.title() if val.isascii() and val.islower() else val
        extracted_nm = _extract_name(trimmed)
        if extracted_nm:
            return extracted_nm
        if len(trimmed.split()) > 6 or any(
            w in trimmed.lower()
            for w in ("paani", "pani", "water", "complaint", "problem", "lodge", "pension", "bijli", "ration", "nahi", "नहीं", "पानी", "शिकायत")
        ):
            return ""
        return trimmed.title() if trimmed.isascii() and trimmed.islower() else trimmed
    elif field_key == "location":
        trimmed = re.sub(
            r"^(?:(?:yes|yeah|ok|okay|ji|sir|madam|haan|जी|हाँ|हां)[,\s]+)+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        for pat in (
            r"^(?:मैं|हम|मेरा\s+(?:जिला|वार्ड|पता|इलाका)|जिला|स्थान|पता)\s*(?:है|:)?\s*(.+?)\s*(?:से\s+बोल\s+रहा\s+हूँ|से\s+बोल\s+रही\s+हूँ|से|में|है)?$",
            r"^(?:my\s+(?:ward\s+(?:name\s+)?is|area\s+is|location\s+is|address\s+is|district\s+is)|ward\s+name\s+is|i\s+(?:live|stay|am\s+living)\s+(?:in|at)|i\s+am\s+from|i'm\s+from|from|at|in|near)\s+(.+)$",
            r"^(.+?)\s+(?:se|mein|me|से|में)$",
        ):
            m = re.match(pat, trimmed, re.IGNORECASE)
            if m and m.group(1).strip():
                candidate = _clean_civic_transcript(m.group(1).strip("।.,!? "))
                return "" if _is_vague_location(candidate) else candidate
        if _is_vague_location(trimmed) or len(trimmed.split()) > 10:
            return ""
        return trimmed
    elif field_key == "duration":
        dur = _extract_duration(cleaned)
        if dur:
            return dur
        for pat in (
            r"^(?:यह\s+समस्या|ये\s+दिक्कत|पिछले|since|for|from|pichle)\s+(.+?)\s*(?:से\s+चल\s+रही\s+है|से\s+बंद\s+है|से\s+लंबित\s+है|से\s+है|से|ago)?$",
        ):
            m = re.match(pat, cleaned, re.IGNORECASE)
            if m and m.group(1).strip():
                return m.group(1).strip("।.,!? ")
        if len(cleaned.split()) > 7:
            return ""
    elif field_key == "amount":
        amt = _extract_amount(cleaned)
        if amt:
            return amt
        digits_only = re.sub(r"[,\s]", "", cleaned)
        if digits_only.isdigit():
            return f"₹{cleaned}"
        return ""
    elif field_key == "utr_number":
        utr = _extract_utr(cleaned)
        if utr:
            return utr
        return cleaned if re.fullmatch(r"[A-Za-z0-9-]{6,26}", cleaned) else ""
    elif field_key == "bank_name":
        bank = _extract_bank_name(cleaned)
        if bank:
            return bank

    return cleaned


def extract_single_field(
    field_key: str,
    spoken_answer: str,
    field_label: str = "",
    language: str = "hi-IN",
) -> dict[str, Any]:
    """Extract ONLY the clean target entity value from a spoken clarifying answer."""
    cleaned = " ".join(spoken_answer.strip().split())
    if not cleaned:
        return {"value": "", "engine": "empty"}

    prompt = (
        "You are NyayaDoot's entity extractor.\n"
        f"The citizen was asked for the field: '{field_label or field_key}' (key: {field_key}).\n"
        f"Language: {language}\n"
        f"Citizen's spoken reply: {cleaned}\n\n"
        "Extract ONLY the clean value for this field—strip conversational filler words "
        "(for example, from 'मेरा नाम मुकेश है' return 'मुकेश'; from 'My name is Mukesh Kumar' return 'Mukesh Kumar'; "
        "from 'मैं गया जिले से बोल रहा हूँ' return 'गया'; from 'यह समस्या 4 महीने से है' return '4 महीने').\n"
        "Keep the extracted value concise and in the same script/language or standard form as spoken.\n"
        'Return ONLY valid JSON: {"value": "<clean extracted value>"}'
    )
    llm_res = _call_llm_json(prompt, validator=lambda p: isinstance(p.get("value"), str) and bool(p["value"].strip()))
    if llm_res:
        val = llm_res["value"].strip()
        if field_key in {"complainant_name", "age", "location", "duration", "amount", "utr_number"}:
            cleaned_val = _strip_field_filler_local(field_key, val)
            if cleaned_val:
                val = cleaned_val
        return {
            "value": val,
            "engine": llm_res.get("_engine", "llm"),
        }

    return {
        "value": _strip_field_filler_local(field_key, cleaned),
        "engine": "local-regex",
    }


def _build_department_subject(dept: dict[str, Any], facts: dict[str, str]) -> str:
    category = dept.get("category", "rti_transparency")
    amount = facts.get("amount")
    amt_suffix = f" involving {amount}" if amount else ""

    subjects = {
        "pension_welfare": f"Urgent Request for Release of Pending Social Security / Welfare Pension{amt_suffix} under RTPS & CPGRAMS",
        "civic_water_sanitation": "Urgent Civic Complaint Regarding Water Supply Disruption / Pipeline Leakage & Sanitation",
        "civic_electricity": "Complaint Regarding Electricity Supply / Transformer / Billing Fault under Electricity Act, 2003",
        "consumer_dispute": f"Consumer Complaint for Deficiency of Service / Refund{amt_suffix} under Consumer Protection Act, 2019",
        "rti_transparency": "Application for Information under Section 6(1) of the Right to Information Act, 2005 (Form-A)",
        "banking_upi_rbi": f"Complaint under RBI Integrated Ombudsman Scheme, 2021 Regarding Banking / UPI / Loan Dispute{amt_suffix}",
        "cyber_scam_1930": f"Urgent Cyber Crime Incident Report & Freeze Request (Helpline 1930){amt_suffix} u/s 66C/66D IT Act, 2000",
        "pds_ration_nfsa": "Complaint Regarding Ration Denial / PDS Fair Price Shop Irregularity under NFSA, 2013 (Sec 14–16)",
        "mgnrega_labour_wages": f"Claim for Unpaid MGNREGA / Labour Wages & Delay Compensation{amt_suffix} under MGNREGA Act, 2005",
        "police_fir_refusal": "Application u/s 173(4) BNSS, 2023 Regarding Refusal by Police Station to Register FIR",
        "health_pmjay_hospital": f"Grievance Regarding Hospital Overcharging / PM-JAY Cashless Denial{amt_suffix} (CGRMS & CPA 2019)",
        "edistrict_rtps_delay": f"First Appeal / Grievance for Time-Bound Issuance of {facts.get('certificate_type', 'e-District Certificate')} under State RTPS Act",
    }
    return subjects.get(category, f"Formal Grievance / Action Request — {dept.get('name', 'Public Authority')}")


def _build_relief_prayer(dept: dict[str, Any], facts: dict[str, str]) -> str:
    category = dept.get("category", "")
    sla = dept.get("sla_days", 30)
    prayers = {
        "pension_welfare": (
            f"It is respectfully prayed that pending social security / welfare pension arrears "
            f"({facts.get('amount', 'as applicable')}, pending {facts.get('duration', 'beyond SLA')}) be released immediately via DBT "
            f"against Beneficiary ID {facts.get('pension_id', 'as per verified Aadhaar/NSAP records')}."
        ),
        "civic_water_sanitation": (
            f"It is respectfully requested that urgent inspection and repair of the water supply / sanitation defect at "
            f"{facts.get('location', 'the reported locality')} be undertaken within {sla} days with safe drinking water restoration."
        ),
        "civic_electricity": (
            f"It is prayed under Section 42(5) of the Electricity Act, 2003 that the supply / transformer / billing fault for "
            f"Consumer No. {facts.get('consumer_no', 'as per records')} be rectified within the {sla}-day statutory timeline."
        ),
        "consumer_dispute": (
            f"It is respectfully prayed u/s 35 of the Consumer Protection Act, 2019 that {facts.get('company_name', 'the Opposite Party')} "
            f"be directed to refund/replace the defective product or deficient service ({facts.get('amount', 'claim amount')}) with compensation."
        ),
        "banking_upi_rbi": (
            f"It is respectfully prayed that the Hon'ble RBI Ombudsman direct {facts.get('bank_name', 'the concerned Bank/NBFC')} "
            f"to immediately reverse/refund the disputed amount ({facts.get('amount', 'as per records')}) along with applicable compensation "
            "for delay under the RBI Integrated Ombudsman Scheme, 2021."
        ),
        "cyber_scam_1930": (
            "It is urgently requested that an immediate cyber complaint / FIR be registered u/s 66C & 66D of the IT Act, 2000, "
            "lien/debit-freeze be placed on the recipient bank/UPI account(s) via the 1930 NCRP system, and recovery proceedings be initiated."
        ),
        "police_fir_refusal": (
            f"In view of the refusal by {facts.get('police_station', 'the concerned Police Station')} to register an FIR u/s 173(1) BNSS, "
            "it is respectfully prayed u/s 173(4) BNSS, 2023 that the Hon'ble Superintendent of Police direct immediate registration of the FIR "
            "and lawful investigation into the cognizable offence."
        ),
        "pds_ration_nfsa": (
            "It is requested that the District Grievance Redressal Officer (DGRO) enquire into the ration denial/overcharging under "
            "Sections 14–16 of NFSA, 2013, ensure immediate release of my entitled foodgrain quota, and take disciplinary action against the FPS dealer."
        ),
        "mgnrega_labour_wages": (
            "It is prayed that unpaid wages be disbursed immediately via DBT along with statutory delay compensation / unemployment allowance "
            "mandated under the 15-day wage rule of MGNREGA Act, 2005."
        ),
        "health_pmjay_hospital": (
            f"It is prayed that {facts.get('hospital_name', 'the empanelled hospital')} be directed to immediately provide cashless treatment / "
            f"refund the unauthorized amount ({facts.get('amount', 'charged illegally')}) under PM-JAY Guidelines & CPA 2019."
        ),
        "edistrict_rtps_delay": (
            f"It is prayed that the pending {facts.get('certificate_type', 'certificate/service')} application "
            f"({facts.get('application_no', 'acknowledgement attached')}) be processed and issued immediately under the notified State RTPS SLA timelines."
        ),
        "rti_transparency": (
            "I request that the certified point-wise information / records sought above be supplied within the statutory 30-day period "
            "under Section 7(1) of the RTI Act, 2005."
        ),
    }
    return prayers.get(
        category,
        f"I respectfully request that this grievance be registered with an official docket number and resolved within the mandated {sla}-day SLA with written/SMS confirmation.",
    )


def _build_formal_narrative(
    dept: dict[str, Any],
    facts: dict[str, str],
    raw_narrative: str,
) -> str:
    """Build a structured formal English statement of facts in local KB mode without inventing facts."""
    name = facts.get("complainant_name") or "the undersigned citizen applicant"
    age = facts.get("age")
    loc = facts.get("location")
    duration = facts.get("duration")
    amount = facts.get("amount")
    category = dept.get("category", "")

    clauses: list[str] = []
    age_clean = str(age).strip() if age else ""
    age_phrase = f", aged {age_clean} years" if age_clean.isdigit() else ""
    loc_phrase = f", residing at / reporting from {loc}" if loc else ""
    clauses.append(
        f"I, {name}{age_phrase}{loc_phrase}, hereby submit this formal grievance before {dept.get('addressee_title') or dept.get('name')}."
    )

    detail_bits: list[str] = []
    category_fields: dict[str, list[tuple[str, str]]] = {
        "pension_welfare": [("pension_id", "Beneficiary / Pension ID")],
        "civic_water_sanitation": [],
        "civic_electricity": [("consumer_no", "Electricity Consumer / CA No.")],
        "consumer_dispute": [
            ("company_name", "Opposite Party / Seller"),
            ("incident_date", "Purchase / Incident Date"),
        ],
        "rti_transparency": [("target_authority", "Target Public Authority (PIO)")],
        "banking_upi_rbi": [
            ("bank_name", "Concerned Bank/Entity"),
            ("utr_number", "UTR/Ref No."),
            ("incident_date", "Transaction Date"),
            ("first_complaint_date", "First Bank Complaint Date"),
        ],
        "cyber_scam_1930": [
            ("fraud_type", "Fraud Category"),
            ("incident_datetime", "Incident Date & Time"),
            ("utr_number", "Transaction/UTR ID"),
            ("suspect_details", "Suspect Identifier"),
        ],
        "police_fir_refusal": [
            ("police_station", "Refusing Police Station"),
            ("refusal_date", "Date of Refusal"),
            ("incident_date", "Incident Date"),
            ("accused_details", "Accused Details"),
        ],
        "mgnrega_labour_wages": [
            ("job_card_no", "Job Card / Worksite"),
            ("days_worked", "Work Period / Days Worked"),
            ("employer_name", "Panchayat / Employer"),
        ],
        "pds_ration_nfsa": [
            ("ration_card_no", "Ration Card"),
            ("dealer_name", "FPS Dealer"),
        ],
        "health_pmjay_hospital": [
            ("hospital_name", "Empanelled Hospital"),
            ("pmjay_id", "PM-JAY / Ayushman ID"),
        ],
        "edistrict_rtps_delay": [
            ("certificate_type", "Certificate / Service Type"),
            ("application_no", "Application / Ack. No."),
        ],
    }

    seen_keys = {"complainant_name", "age", "location", "duration", "amount"}
    for key, label in category_fields.get(category, []):
        seen_keys.add(key)
        if facts.get(key):
            detail_bits.append(f"{label}: {facts[key]}")

    for extra_k, extra_v in facts.items():
        if extra_k not in seen_keys and isinstance(extra_v, str) and extra_v.strip():
            detail_bits.append(f"{FIELD_LABELS.get(extra_k, extra_k.replace('_', ' ').title())}: {extra_v.strip()}")

    if duration:
        detail_bits.append(f"Pending Duration: {duration}")
    if amount:
        detail_bits.append(f"Amount Involved: {amount}")

    if detail_bits:
        clauses.append("Verified particulars recorded from the complainant's statement: " + "; ".join(detail_bits) + ".")

    if raw_narrative.strip():
        clauses.append(f'Complainant\'s original account: "{raw_narrative.strip()}"')
    return " ".join(clauses)


def _build_portal_copy_fields(
    dept: dict[str, Any],
    facts: dict[str, str],
    subject: str,
    safe_narrative: str,
) -> list[dict[str, str]]:
    """Build exact portal form copy-paste fields tailored to each department."""
    fields: list[dict[str, str]] = [
        {"label": "Target Portal", "value": dept.get("portal", "")},
        {"label": "Complainant Name", "value": facts.get("complainant_name") or "Citizen Applicant"},
    ]
    seen_keys = {"complainant_name", "age", "amount"}
    if facts.get("age"):
        fields.append({"label": "Applicant Age", "value": facts["age"]})
    for req_field in dept.get("required_fields", []):
        k = req_field["key"]
        seen_keys.add(k)
        if k in {"complainant_name", "age"}:
            continue
        val = facts.get(k)
        if val:
            fields.append({"label": req_field["label"], "value": val})
    for extra_k, extra_v in facts.items():
        if extra_k not in seen_keys and isinstance(extra_v, str) and extra_v.strip():
            fields.append(
                {
                    "label": FIELD_LABELS.get(extra_k, extra_k.replace("_", " ").title()),
                    "value": extra_v.strip(),
                }
            )
    if facts.get("amount"):
        fields.append({"label": "Disputed / Claim Amount", "value": facts["amount"]})
    fields.append({"label": "Subject / Title", "value": subject})
    fields.append({"label": "Portal Description (Copy-Ready)", "value": safe_narrative})
    return fields


def get_language_label(lang_code: str | None) -> str:
    """Return human-readable display label (e.g., 'తెలుగు (Telugu)') for a language code."""
    norm = _normalize_lang(lang_code) or "en-IN"
    cfg = LANGUAGE_PROMPTS.get(norm)
    if cfg and cfg.get("label"):
        return cfg["label"]
    return "English (India)"


def _normalize_lang(raw: str | None) -> str | None:
    if not raw:
        return None
    val = raw.strip().lower().replace("_", "-")
    mapping = {
        "hi": "hi-IN",
        "hi-in": "hi-IN",
        "hindi": "hi-IN",
        "bho": "bho-IN",
        "bho-in": "bho-IN",
        "bhojpuri": "bho-IN",
        "te": "te-IN",
        "te-in": "te-IN",
        "telugu": "te-IN",
        "ta": "ta-IN",
        "ta-in": "ta-IN",
        "tamil": "ta-IN",
        "kn": "kn-IN",
        "kn-in": "kn-IN",
        "kannada": "kn-IN",
        "ml": "ml-IN",
        "ml-in": "ml-IN",
        "malayalam": "ml-IN",
        "bn": "bn-IN",
        "bn-in": "bn-IN",
        "bengali": "bn-IN",
        "mr": "mr-IN",
        "mr-in": "mr-IN",
        "marathi": "mr-IN",
        "gu": "gu-IN",
        "gu-in": "gu-IN",
        "gujarati": "gu-IN",
        "pa": "pa-IN",
        "pa-in": "pa-IN",
        "punjabi": "pa-IN",
        "panjabi": "pa-IN",
        "or": "or-IN",
        "or-in": "or-IN",
        "od": "or-IN",
        "od-in": "or-IN",
        "odia": "or-IN",
        "oriya": "or-IN",
        "as": "as-IN",
        "as-in": "as-IN",
        "assamese": "as-IN",
        "ur": "ur-IN",
        "ur-in": "ur-IN",
        "urdu": "ur-IN",
        "en": "en-IN",
        "en-in": "en-IN",
        "en-us": "en-IN",
        "en-gb": "en-IN",
        "english": "en-IN",
    }
    return mapping.get(val)


def _infer_text_language(text: str) -> str:
    """Detect pan-India scripts and code-mixed Romanized markers deterministically."""
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "te-IN"
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "ta-IN"
    if re.search(r"[\u0C80-\u0CFF]", text):
        return "kn-IN"
    if re.search(r"[\u0D00-\u0D7F]", text):
        return "ml-IN"
    if re.search(r"[\u0A80-\u0AFF]", text):
        return "gu-IN"
    if re.search(r"[\u0A00-\u0A7F]", text):
        return "pa-IN"
    if re.search(r"[\u0B00-\u0B7F]", text):
        return "or-IN"
    if re.search(r"[\u0600-\u06FF]", text):
        return "ur-IN"
    if re.search(r"[\u0980-\u09FF]", text):
        if re.search(r"[\u09F0\u09F1]", text):
            return "as-IN"
        return "bn-IN"
    if re.search(r"[\u0900-\u097F]", text):
        if any(m in text for m in ("आहे", "नाही", "माझे", "माझं", "तुमची", "तुमचा", "तक्रार", "ठाणे", "रुग्णालय", "सांगा")):
            return "mr-IN"
        if any(m in text for m in ("रउआ", "राउर", "बताईं", "कइलस", "खातिर", "भइल", "बा ", "बानी")):
            return "bho-IN"
        return "hi-IN"

    lowered = text.lower()
    if any(re.search(rf"\b{w}\b", lowered) for w in ("naaku", "naku", "undi", "ledu", "cheppandi", "neellu", "maaku", "ikkada", "pampandi", "chesaru")):
        return "te-IN"
    if any(re.search(rf"\b{w}\b", lowered) for w in ("enakku", "venum", "thanni", "tanni", "kudineer", "sollunga", "irukku", "pannunga", "kaasu", "illa")):
        return "ta-IN"
    if any(re.search(rf"\b{w}\b", lowered) for w in ("nanage", "neeru", "beku", "maadi", "helri")):
        return "kn-IN"
    if any(re.search(rf"\b{w}\b", lowered) for w in ("enikku", "vellam", "parayu", "venam", "illa")):
        return "ml-IN"
    if any(re.search(rf"\b{w}\b", lowered) for w in ("raua", "raur", "kailas", "khaitir", "bhail", "bhojpuri")):
        return "bho-IN"
    if any(re.search(rf"\b{w}\b", lowered) for w in ("mala", "tumhi", "aahe", "nahi aahe", "takrar", "paise dya")):
        return "mr-IN"
    if any(re.search(rf"\b{w}\b", lowered) for w in ("aamar", "taka", "joma", "parchi", "ekhono", "paini")):
        return "bn-IN"
    if any(re.search(rf"\b{w}\b", lowered) for w in ("mane", "tamne", "paisa nathi", "karo ne", "chhe")):
        return "gu-IN"
    if any(re.search(rf"\b{w}\b", lowered) for w in ("mera", "meri", "mere", "humara", "hamara", "nahi", "paisa", "paise", "thana", "kotedar", "bijli", "paani", "vidhwa", "bol raha", "bol rahi", "kar do", "band hai")):
        return "hi-IN"
    return "en-IN"


def _detect_language_with_sarvam(text: str) -> str | None:
    """Identify text language using Sarvam AI /text-lid when SARVAM_API_KEY is configured."""
    sarvam_key = _clean_api_key("SARVAM_API_KEY")
    snippet = " ".join((text or "").strip().split())
    if not sarvam_key or len(snippet) < 3:
        return None
    try:
        req = urllib.request.Request(
            "https://api.sarvam.ai/text-lid",
            data=json.dumps({"input": snippet[:1000]}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "api-subscription-key": sarvam_key,
            },
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return _normalize_lang(data.get("language_code"))
    except _HTTP_CALL_EXCEPTIONS as exc:
        _log_provider_error("sarvam:text-lid", exc)
        return None


def _resolve_text_language(text: str, language_hint: str = "auto") -> str:
    """Resolve text language using Sarvam /text-lid (when available) plus deterministic Indic rules."""
    if language_hint and language_hint != "auto":
        return _normalize_lang(language_hint) or "en-IN"
    local_lang = _infer_text_language(text)
    sarvam_lang = _detect_language_with_sarvam(text)
    if not sarvam_lang:
        return local_lang
    if sarvam_lang == "hi-IN" and local_lang == "bho-IN":
        return "bho-IN"
    if sarvam_lang == "en-IN" and local_lang != "en-IN":
        return local_lang
    return sarvam_lang


def _build_english_summary(
    dept: dict[str, Any],
    facts: dict[str, str],
    statutes: list[dict[str, Any]],
) -> str:
    dept_name = dept.get("short_title") or dept.get("name") or "Public Authority"
    portal = dept.get("portal") or "Official Portal"
    name = facts.get("complainant_name") or "Citizen"
    loc = facts.get("location") or "Not specified"
    law = ", ".join(s["act"] for s in statutes[:2]) or "Citizen Grievance Charter"
    return (
        f"Your grievance has been routed to {dept_name} ({portal}). "
        f"Complainant: {name}. Location: {loc}. Verified legal basis: {law}."
    )


def _build_localized_summary(
    language: str,
    dept: dict[str, Any],
    facts: dict[str, str],
    statutes: list[dict[str, Any]],
) -> str:
    lang_cfg = LANGUAGE_PROMPTS.get(language, LANGUAGE_PROMPTS["en-IN"])
    dept_name = dept.get("short_title") or dept.get("name") or "Public Authority"
    portal = dept.get("portal") or "Official Portal"
    name = facts.get("complainant_name") or ("आवेदक" if language in ("hi-IN", "bho-IN", "mr-IN") else "Citizen")
    loc = facts.get("location") or ("अनिर्दिष्ट" if language in ("hi-IN", "bho-IN", "mr-IN") else "Not specified")
    law = ", ".join(s["act"] for s in statutes[:2]) or "Citizen Grievance Charter"

    if language == "hi-IN":
        return (
            f"{lang_cfg['summary_prefix']} आपकी शिकायत '{dept_name}' ({portal}) के लिए तैयार की गई है। "
            f"शिकायतकर्ता: {name}, स्थान: {loc}। लागू कानून: {law}।"
        )
    if language == "bho-IN":
        return (
            f"{lang_cfg['summary_prefix']} राउर अरजी '{dept_name}' ({portal}) खातिर तैयार बा। "
            f"नाम: {name}, जगह: {loc}। लागू नियम: {law}।"
        )
    if language == "te-IN":
        return (
            f"{lang_cfg['summary_prefix']} మీ ఫిర్యాదు '{dept_name}' ({portal}) కోసం సిద్ధమైంది. "
            f"పేరు: {name}, ప్రాంతం: {loc}. వర్తించే చట్టం: {law}."
        )
    if language == "bn-IN":
        return (
            f"{lang_cfg['summary_prefix']} আপনার অভিযোগ '{dept_name}' ({portal})-এর জন্য তৈরি হয়েছে। "
            f"নাম: {name}, স্থান: {loc}। প্রযোজ্য আইন: {law}।"
        )
    if language == "mr-IN":
        return (
            f"{lang_cfg['summary_prefix']} तुमची तक्रार '{dept_name}' ({portal}) साठी तयार आहे। "
            f"नाव: {name}, ठिकाण: {loc}। लागू कायदा: {law}।"
        )
    if language != "en-IN":
        return f"{lang_cfg['summary_prefix']} {_build_english_summary(dept, facts, statutes)}"
    return f"{lang_cfg['summary_prefix']} {_build_english_summary(dept, facts, statutes)}"


def _detect_retry_issue(
    cleaned: str,
    ranked: list[dict[str, Any]],
) -> tuple[str, str] | None:
    """Detect whether spoken text is too short, noise-garbled, or pure emotional venting."""
    if len(cleaned) < 10:
        return "short", "short_retry"

    # Noise / garbled signal: mostly non-letter punctuation, repeated fragments, or <= 2 short tokens without digits
    words = [w for w in re.split(r"\s+", cleaned) if w]
    alpha_chars = sum(1 for ch in cleaned if ch.isalpha())
    if alpha_chars < 6 or (len(words) <= 2 and not re.search(r"\d", cleaned)):
        return "noise", "noise_retry"

    # Pure emotional venting: distress phrases with zero KB department hits and no extracted numbers/locations
    top_score = ranked[0]["score"] if ranked else 0
    vent_terms = (
        "pareshan", "tension", "dukhi", "rona", "mar ja", "kya karu", "kya karoon",
        "please help", "help me", "madad", "bahut bura", "bahut takleef", "taklif",
        "परेशान", "मदद", "रो", "दुखी", "तकलीफ", "హెల్ప్", "సాయం", "সাহায্য", "मदत",
    )
    lowered = cleaned.lower()
    if top_score == 0 and any(v in lowered for v in vent_terms) and not re.search(r"\d", cleaned):
        return "vent", "vent_retry"

    return None


def _compute_field_confidence(
    facts: dict[str, str],
    cleaned: str,
    llm_result: dict[str, Any] | None,
) -> tuple[dict[str, float], list[dict[str, str]]]:
    """Estimate per-entity confidence and surface uncertain names, amounts, dates, or IDs for read-back."""
    key_fields = (
        ("complainant_name", "Name"),
        ("location", "District / Location"),
        ("amount", "Amount"),
        ("incident_date", "Incident Date"),
        ("application_no", "Application No."),
        ("utr_number", "UTR / Reference No."),
        ("ration_card_no", "Ration Card No."),
        ("job_card_no", "Job Card No."),
    )
    conf_map: dict[str, float] = {}
    low_fields: list[dict[str, str]] = []
    lowered = cleaned.lower()

    for key, label in key_fields:
        val = facts.get(key)
        if not val:
            continue
        score = 0.88
        if llm_result and key in (llm_result.get("extracted_fields") or {}):
            score = 0.90
        elif key == "location" and not any(
            w in lowered for w in ("ward", "sector", "block", "district", "zile", "panchayat", "tehsil")
        ):
            score = 0.58
        elif key == "incident_date" and "approx." in val:
            score = 0.62
        elif key in ("application_no", "utr_number") and len(val) < 8:
            score = 0.55
        conf_map[key] = round(score, 2)
        if score < 0.70:
            low_fields.append({"field": key, "label": label, "value": val, "confidence": str(round(score, 2))})

    return conf_map, low_fields


_VOICE_EDIT_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "complainant_name": ("name", "naam", "नाम", "नाव", "పేరు"),
    "age": ("age", "umar", "umr", "years old", "उम्र", "उमर", "आयु", "वय", "వయస్సు", "বয়স"),
    "location": ("district", "jila", "zila", "location", "address", "ward", "block", "tehsil", "place", "jagah", "जिला", "पता", "स्थान"),
    "amount": ("amount", "rupees", "paisa", "money", "raqam", "रकम", "पैसा", "राशि"),
    "incident_date": ("incident date", "date", "tarikh", "तारीख"),
    "first_complaint_date": ("first complaint", "bank complaint date", "complaint date"),
    "duration": ("duration", "days", "months", "time", "din", "mahine", "महीने", "दिन"),
    "bank_name": ("bank", "बैंक", "बँक"),
    "utr_number": ("utr", "reference", "transaction id", "txn"),
    "fraud_type": ("fraud type", "scam type", "fraud"),
    "suspect_details": ("suspect", "fraudster", "scammer", "caller", "upi id"),
    "police_station": ("police station", "thana", "थाना", "पोलीस ठाणे"),
    "refusal_date": ("refusal date", "refused on"),
    "accused_details": ("accused", "आरोपी"),
    "ration_card_no": ("ration card", "ration number", "राशन कार्ड"),
    "dealer_name": ("dealer", "kotedar", "fps", "कोटेदार", "डीलर"),
    "job_card_no": ("job card", "जॉब कार्ड"),
    "days_worked": ("days worked", "work days"),
    "employer_name": ("employer", "panchayat", "contractor", "ठेकेदार", "पंचायत"),
    "application_no": ("application", "acknowledgement", "ack", "आवेदन"),
    "certificate_type": ("certificate", "प्रमाण पत्र"),
    "consumer_no": ("consumer", "ca number", "meter", "मीटर"),
    "company_name": ("company", "seller", "brand", "दुकान", "कंपनी"),
    "target_authority": ("authority", "pio", "office", "विभाग"),
    "hospital_name": ("hospital", "अस्पताल", "रुग्णालय"),
    "pmjay_id": ("pmjay", "pm-jay", "ayushman", "आयुष्मान"),
    "pension_id": ("pension id", "beneficiary id", "पेंशन आईडी"),
}


def parse_voice_edit_command(
    command: str,
    language: str = "en-IN",
    current_fields: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Parse a single-detail spoken correction like 'Change age to 54' or 'district Gaya kar do'."""
    cleaned = " ".join(command.strip().split())
    lowered = cleaned.lower()
    if not cleaned:
        return {"matched": False, "field": None, "value": None}

    # Check explicit English pattern: "change/set/update [the] <field> to <value>"
    m_en = re.search(
        r"(?:change|set|update|correct|fix|make)\s+(?:the\s+|my\s+)?([a-z\s/-]{2,30}?)\s+(?:to|as|is)\s+(.+)$",
        cleaned,
        re.IGNORECASE,
    )
    if m_en:
        raw_field = m_en.group(1).strip().lower()
        new_val = m_en.group(2).strip().rstrip(".")
        for target_key, aliases in _VOICE_EDIT_FIELD_ALIASES.items():
            if any(a in raw_field for a in aliases):
                return {"matched": True, "field": target_key, "value": new_val}

    # Check Hinglish/Hindi pattern: "<field> [ko] <value> kar do / hai"
    m_hi = re.search(
        r"([a-z\u0900-\u097F\s/-]{2,30}?)\s+(?:ko\s+|ke\s+)?(.+?)\s+(?:kar do|kardo|kar dijiye|hai|h|कर दो|करें)\s*$",
        cleaned,
        re.IGNORECASE,
    )
    if m_hi:
        raw_field = m_hi.group(1).strip().lower()
        new_val = m_hi.group(2).strip().rstrip("।.")
        for target_key, aliases in _VOICE_EDIT_FIELD_ALIASES.items():
            if any(a in raw_field for a in aliases):
                return {"matched": True, "field": target_key, "value": new_val}

    # Fallback: check if any alias appears in command and extract trailing value after ':' or 'is'
    for target_key, aliases in _VOICE_EDIT_FIELD_ALIASES.items():
        for alias in aliases:
            m_tail = re.search(rf"\b{re.escape(alias)}\b\s*(?:is|:|=|to)\s*(.+)$", lowered, re.IGNORECASE)
            if m_tail:
                val = cleaned[m_tail.start(1):].strip().rstrip(".")
                if val:
                    return {"matched": True, "field": target_key, "value": val}

    # Optional LLM fallback for natural regional/vernacular corrections
    valid_keys = list(FIELD_LABELS.keys())
    llm_prompt = (
        "Parse this citizen's quick correction command into ONE form field key and new value.\n"
        f"Valid field keys: {json.dumps(valid_keys)}\n"
        f"Language: {language}\n"
        f"Current fields: {json.dumps(current_fields or {}, ensure_ascii=False)}\n"
        f"Command: {cleaned}\n\n"
        'Return ONLY JSON: {"matched": true/false, "field": "<key or null>", "value": "<new value or null>"}'
    )
    llm_parsed = _call_llm_json(
        llm_prompt,
        validator=lambda p: isinstance(p.get("matched"), bool),
    )
    if (
        llm_parsed
        and llm_parsed.get("matched")
        and llm_parsed.get("field") in FIELD_LABELS
        and isinstance(llm_parsed.get("value"), str)
        and llm_parsed["value"].strip()
    ):
        return {
            "matched": True,
            "field": llm_parsed["field"],
            "value": llm_parsed["value"].strip(),
            "engine": llm_parsed.get("_engine", "llm"),
        }

    return {"matched": False, "field": None, "value": None, "current_fields": current_fields or {}}


_VAGUE_COMPLAINT_FILLER = {
    "mere", "mera", "meri", "hamara", "hamari", "humara", "humari", "area", "locality",
    "ward", "no", "number", "sector", "block", "district", "mein", "me", "se", "ko",
    "ki", "ka", "ke", "hai", "hain", "ho", "raha", "rahi", "dikkat", "pareshani",
    "problem", "problems", "issue", "issues", "complaint", "complaints", "grievance",
    "lodge", "karna", "karni", "kar", "karo", "banani", "banana", "help", "madad",
    "please", "i", "have", "a", "an", "the", "in", "at", "on", "my", "our", "here",
    "there", "is", "are", "want", "to", "file", "make", "register", "hello", "hi",
    "namaste", "sir", "madam", "ji", "for", "since", "days", "weeks", "months", "years",
    "samasya", "समस्या", "दिक्कत", "शिकायत", "कम्प्लेन", "परेशानी", "मदद", "वार्ड", "मेरा", "मेरे", "में", "है",
}

_TRUSTED_PORTAL_HOSTS = (
    "pgportal.gov.in",
    "nalsa.gov.in",
    "ecourts.gov.in",
    "digitalpolice.gov.in",
    "samadhan.labour.gov.in",
    "consumerhelpline.gov.in",
    "rtionline.gov.in",
    "cms.rbi.org.in",
    "cybercrime.gov.in",
    "nfsa.gov.in",
    "cgrms.pmjay.gov.in",
    "incometax.gov.in",
    "parivahan.gov.in",
    "railmadad.indianrailways.gov.in",
    "dot.gov.in",
    "sancharsaathi.gov.in",
)


def _has_concrete_complaint_topic(text: str) -> bool:
    """Return True if text states a concrete legal/civic subject rather than just a vague greeting/location."""
    tokens = [t.lower().strip(".,!?।:-") for t in (text or "").split()]
    substantive = [
        t for t in tokens
        if t and not t.isdigit() and t not in _VAGUE_COMPLAINT_FILLER
    ]
    return len(substantive) >= 2


def _apply_custom_routing(
    dept: dict[str, Any],
    llm_payload: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """Overlay LLM custom_routing onto dept_general_legal without mutating global templates."""
    cloned = dict(dept)
    if cloned.get("id") != GENERAL_LEGAL_DEPT["id"] or not isinstance(llm_payload, dict):
        return cloned, None
    routing = llm_payload.get("custom_routing")
    if not isinstance(routing, dict):
        return cloned, None

    auth_name = str(routing.get("authority_name") or "").strip()
    if auth_name:
        cloned["name"] = auth_name
        cloned["short_title"] = auth_name[:60]
    addressee = str(routing.get("addressee_title") or "").strip()
    if addressee:
        cloned["addressee_title"] = addressee
    portal_name = str(routing.get("portal_name") or "").strip()
    if portal_name:
        cloned["portal"] = portal_name
    raw_url = str(routing.get("portal_url") or "").strip()
    if raw_url.startswith("https://") and any(host in raw_url for host in _TRUSTED_PORTAL_HOSTS):
        cloned["portal_url"] = raw_url
    esc = str(routing.get("escalation_authority") or "").strip()
    if esc:
        cloned["escalation_authority"] = esc
    try:
        sla_val = int(routing.get("sla_days")) if routing.get("sla_days") is not None else None
        if sla_val and 1 <= sla_val <= 180:
            cloned["sla_days"] = sla_val
    except (TypeError, ValueError):
        pass

    h_num_raw = str(routing.get("helpline_number") or "").strip()
    h_num_match = re.search(r"(\d[\d\s-]{2,15}\d|\d{3,6})", h_num_raw)
    h_num = h_num_match.group(1).strip() if h_num_match else ""
    h_lbl = str(routing.get("helpline_label") or "").strip()
    if h_num:
        cloned["helpline"] = {
            "number": h_num,
            "label": h_lbl or "Legal Aid / Grievance Helpline",
        }

    raw_att = routing.get("attachments")
    if isinstance(raw_att, list):
        clean_att = [str(a).strip() for a in raw_att if str(a).strip()]
        if clean_att:
            cloned["attachments"] = clean_att[:6]

    custom_statutes: list[dict[str, Any]] | None = None
    raw_laws = routing.get("applicable_laws")
    if isinstance(raw_laws, list):
        parsed_laws: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_laws[:4]):
            if not isinstance(item, dict):
                continue
            act = str(item.get("act") or "").strip()
            if not act:
                continue
            parsed_laws.append(
                {
                    "id": f"statute_custom_{idx + 1}",
                    "act": act,
                    "section": str(item.get("section") or "Applicable Provisions").strip(),
                    "summary": str(item.get("summary") or "Relevant Indian statutory protection.").strip(),
                    "verified_source": str(item.get("verified_source") or "Indian Statutory Law").strip(),
                }
            )
        if parsed_laws:
            custom_statutes = parsed_laws

    return cloned, custom_statutes


_SPECIFIC_WATER_SANITATION_RE = re.compile(
    r"\b(?:water\s+supply|drinking\s+water|drinking|tap|pipe|pipeline|sewer|drain|nala|garbage|kachra|sanitation|contaminated|paani|pani|jal|neellu|tanni|thanni)\b"
    r"|पानी|जल|नाली|कचरा|నీళ్ళు|త్రాగునీరు|కాలువ|చెత్త|தண்ணீர்|குடிநீர்|சாக்கடை|ನೀರು",
    re.IGNORECASE,
)
_STORMWATER_ONLY_RE = re.compile(
    r"\b(?:rainwater|rain\s*water|stormwater|storm\s*water|waterlogging|water\s*logging|floodwater|puddle)\b",
    re.IGNORECASE,
)


def _is_ambiguous_water_complaint(text: str, ranked: list[dict[str, Any]]) -> bool:
    """Return True when only generic 'water' matches without specific supply/pipe/sewer/sanitation evidence."""
    if not text or not ranked:
        return False
    top = ranked[0]
    if top["department"].get("id") != "dept_municipal_water":
        return False
    if _SPECIFIC_WATER_SANITATION_RE.search(text):
        return False
    return top.get("score", 0) <= 3 and top.get("hits", 0) <= 1


def _resolve_department_selection(
    ranked: list[dict[str, Any]],
    selected_department_id: str | None = None,
    llm_dept_id: str | None = None,
    llm_confidence: float | None = None,
    llm_alternates: list[str] | None = None,
    has_concrete_topic: bool = False,
    text: str = "",
) -> tuple[dict[str, Any], float, bool, list[dict[str, Any]]]:
    """Resolve matched department (12 specialized or general legal), confidence, ambiguity, and candidates."""
    score_by_id = {item["department"]["id"]: int(item.get("score", 0)) for item in ranked}
    top_score = ranked[0]["score"] if ranked else 0
    second_score = ranked[1]["score"] if len(ranked) > 1 else 0
    ambiguous_water = _is_ambiguous_water_complaint(text, ranked)
    stormwater_only = bool(
        text
        and _STORMWATER_ONLY_RE.search(text)
        and score_by_id.get("dept_municipal_water", 0) == 0
        and not _SPECIFIC_WATER_SANITATION_RE.search(text)
    )

    forced_dept = get_department_by_id(selected_department_id)
    if forced_dept:
        dept = forced_dept
        confidence = 0.98
        needs_disambiguation = False
    elif ambiguous_water:
        # Generic outdoor 'dirty water' / 'water entering after rainfall' without pipe/sewer/supply terms
        # should trigger clarification between Municipal Water/Sanitation and Municipal Stormwater/General Civic.
        dept = get_department_by_id("dept_municipal_water") or dict(GENERAL_LEGAL_DEPT)
        confidence = min(float(llm_confidence if llm_confidence is not None else 0.54), 0.56)
        needs_disambiguation = True
    elif llm_dept_id and get_department_by_id(llm_dept_id):
        # Guardrail 1: Never allow an LLM guess for a zero-KB specialized bucket (e.g. Municipal Water on
        # exposed electrical wires or damaged electric poles) to override a clear KB specialized winner.
        if (
            llm_dept_id != GENERAL_LEGAL_DEPT["id"]
            and score_by_id.get(llm_dept_id, 0) == 0
            and top_score >= 3
            and (top_score - second_score) >= 2
        ):
            dept = ranked[0]["department"]
            confidence = max(0.66, float(ranked[0]["confidence"]))
            needs_disambiguation = False
        # Guardrail 2: Stormwater / stagnant rainwater without drinking-water, pipe, or sewer keywords
        # must route consistently to dept_general_legal across both local and live pipelines.
        elif llm_dept_id == "dept_municipal_water" and stormwater_only:
            dept = dict(GENERAL_LEGAL_DEPT)
            confidence = 0.72
            needs_disambiguation = False
        else:
            dept = get_department_by_id(llm_dept_id) or (ranked[0]["department"] if ranked else dict(GENERAL_LEGAL_DEPT))
            confidence = float(llm_confidence if llm_confidence is not None else 0.82)
            needs_disambiguation = confidence < 0.62
    else:
        if top_score == 0 and has_concrete_topic:
            dept = dict(GENERAL_LEGAL_DEPT)
            confidence = 0.72
            needs_disambiguation = False
        else:
            dept = ranked[0]["department"] if ranked else dict(GENERAL_LEGAL_DEPT)
            confidence = ranked[0]["confidence"] if ranked else 0.35
            needs_disambiguation = (
                top_score == 0
                or (second_score > 0 and (top_score - second_score) <= 2)
                or (confidence < 0.55)
            )

    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if ambiguous_water:
        for cid, conf_val in (("dept_municipal_water", 0.54), (GENERAL_LEGAL_DEPT["id"], 0.48)):
            cdept = get_department_by_id(cid)
            if cdept and cdept["id"] not in seen_ids:
                seen_ids.add(cdept["id"])
                desc = (
                    "Municipal stormwater drainage, road waterlogging, or neighbour/property drainage"
                    if cid == GENERAL_LEGAL_DEPT["id"]
                    else cdept.get("description", "")
                )
                candidates.append(
                    {
                        "id": cdept["id"],
                        "short_title": (
                            "Stormwater / Road Drainage (Municipal)"
                            if cid == GENERAL_LEGAL_DEPT["id"]
                            else cdept.get("short_title", cdept["name"])
                        ),
                        "name": cdept["name"],
                        "description": desc,
                        "portal": cdept["portal"],
                        "confidence": conf_val,
                    }
                )
    if llm_alternates:
        for cid in [dept.get("id"), *llm_alternates]:
            cdept = get_department_by_id(cid)
            if cdept and cdept["id"] not in seen_ids:
                seen_ids.add(cdept["id"])
                candidates.append(
                    {
                        "id": cdept["id"],
                        "short_title": cdept.get("short_title", cdept["name"]),
                        "name": cdept["name"],
                        "description": cdept.get("description", ""),
                        "portal": cdept["portal"],
                        "confidence": round(
                            confidence if cdept["id"] == dept["id"] else max(0.35, confidence - 0.15),
                            2,
                        ),
                    }
                )
    for item in ranked:
        cdept = item["department"]
        if cdept["id"] not in seen_ids:
            seen_ids.add(cdept["id"])
            candidates.append(
                {
                    "id": cdept["id"],
                    "short_title": cdept.get("short_title", cdept["name"]),
                    "name": cdept["name"],
                    "description": cdept.get("description", ""),
                    "portal": cdept["portal"],
                    "confidence": item["confidence"],
                }
            )
    return dept, round(float(confidence), 2), needs_disambiguation, candidates[:3]


def _merge_facts(
    cleaned_narrative: str,
    llm_fields: dict[str, Any] | None = None,
    explicit_values: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Extract local facts, merge optional LLM facts, and apply citizen-confirmed overrides."""
    cleaned_narrative = _clean_civic_transcript(cleaned_narrative)
    merged = _extract_local_fields(cleaned_narrative)
    relative_dates = _resolve_relative_dates(cleaned_narrative, include_durations=False)
    if relative_dates and not merged.get("incident_date"):
        merged["incident_date"] = relative_dates[0]

    if isinstance(llm_fields, dict):
        for k, v in llm_fields.items():
            cleaned_v = str(v).strip() if v is not None else ""
            if not cleaned_v or cleaned_v.lower() in {"null", "none", "n/a", "unknown"}:
                continue
            if k == "complainant_name":
                cleaned_v = _strip_field_filler_local("complainant_name", cleaned_v)
                if not cleaned_v:
                    continue
            if k == "location":
                cleaned_v = _strip_field_filler_local("location", cleaned_v)
                if not cleaned_v or _is_vague_location(cleaned_v):
                    continue
            if k == "age":
                parsed_age = _strip_field_filler_local("age", cleaned_v)
                if not parsed_age:
                    continue
                cleaned_v = parsed_age
            merged.setdefault(k, cleaned_v)

    if merged.get("location") and _is_vague_location(merged["location"]):
        merged.pop("location", None)

    if explicit_values:
        for k, v in explicit_values.items():
            if isinstance(v, str) and v.strip():
                merged[k] = v.strip()

    incident_dates: list[str] = []
    if merged.get("incident_date"):
        incident_dates.append(merged["incident_date"])
    for rd in relative_dates:
        if rd not in incident_dates:
            incident_dates.append(rd)
    return merged, incident_dates


def _build_clarifying_questions(
    dept: dict[str, Any],
    merged_facts: dict[str, str],
    resolved_lang: str,
    llm_question_map: dict[str, tuple[str, str | None]] | None = None,
    include_core: bool = False,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Build prioritized missing-field questions with both localized prompt and prompt_en."""
    qmap = llm_question_map or {}
    questions: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_if_missing(key: str, label: str, placeholder: str) -> None:
        if key in seen or merged_facts.get(key):
            return
        seen.add(key)
        llm_entry = qmap.get(key)
        prompt_text = (llm_entry[0] if llm_entry else None) or _get_field_prompt(key, resolved_lang, label)
        prompt_en = (llm_entry[1] if llm_entry and llm_entry[1] else None) or _get_field_prompt_en(key, label)
        questions.append(
            {
                "field": key,
                "label": label,
                "placeholder": placeholder,
                "prompt": prompt_text,
                "prompt_en": prompt_en,
                "prompt_source": "llm" if key in qmap else "static",
            }
        )

    ordered_fields = sorted(dept.get("required_fields", []), key=lambda x: x.get("priority", 99))
    if include_core:
        _add_if_missing("complainant_name", "Complainant / Applicant Name", "e.g. Kamla Devi")
        _add_if_missing("age", "Applicant Age (Years)", "e.g. 54")
        _add_if_missing("location", "Location / Ward / District", "e.g. Ward 14, Patna")

    for req_field in ordered_fields:
        if req_field.get("optional_for_prompt"):
            continue
        _add_if_missing(
            req_field["key"],
            req_field.get("label") or FIELD_LABELS.get(req_field["key"], req_field["key"]),
            req_field.get("placeholder", ""),
        )

    return questions[:limit]


def _ensure_clarified_facts_in_narrative(
    narrative: str,
    merged_facts: dict[str, str],
    explicit_values: dict[str, str] | None,
) -> str:
    """Guarantee clarified citizen details (e.g., age, location) are reflected in LLM-drafted narratives."""
    if not explicit_values:
        return narrative
    missing_bits: list[str] = []
    lower_narr = narrative.lower()
    for key, val in explicit_values.items():
        clean_v = str(val or "").strip()
        if not clean_v:
            continue
        effective = merged_facts.get(key, clean_v)
        if effective.lower() not in lower_narr:
            label = FIELD_LABELS.get(key, key.replace("_", " ").title())
            missing_bits.append(f"{label}: {effective}")
    if missing_bits:
        return f"{narrative.rstrip()} Confirmed citizen details: {'; '.join(missing_bits)}."
    return narrative


def _build_draft_payload(
    dept: dict[str, Any],
    merged_facts: dict[str, str],
    raw_narrative: str,
    resolved_lang: str,
    llm_payload: dict[str, Any] | None = None,
    explicit_values: dict[str, str] | None = None,
    phase2: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build bilingual summaries, verified statutes, formal_complaint, portal_kit, and portal_autofill."""
    effective_dept, custom_statutes = _apply_custom_routing(dept, llm_payload)
    category = effective_dept.get("category", "general_legal_grievance")

    p2_class = (phase2 or {}).get("classification") or {}
    p2_juris = (phase2 or {}).get("jurisdiction") or {}
    p2_auth = (phase2 or {}).get("authority_resolution") or {}

    if phase2:
        is_custom_routed = bool(
            effective_dept.get("id") == GENERAL_LEGAL_DEPT["id"]
            and custom_statutes is not None
            and p2_class.get("category_id") == "cat_general_legal"
        )
        effective_dept = sync_legacy_department_with_phase2(
            base_dept=effective_dept,
            classification=p2_class,
            authority_resolution=p2_auth,
            is_custom_routed=is_custom_routed,
        )

    if custom_statutes:
        statutes = custom_statutes
    elif p2_class.get("statute_categories"):
        seen_st_ids: set[str] = set()
        merged_statutes: list[dict[str, Any]] = []
        for scat in p2_class["statute_categories"]:
            for st in get_verified_statutes(scat):
                if st["id"] not in seen_st_ids:
                    seen_st_ids.add(st["id"])
                    merged_statutes.append(st)
        statutes = merged_statutes or get_verified_statutes(category)
    else:
        statutes = get_verified_statutes(category)

    formal_subject = (llm_payload or {}).get("formal_subject") or _build_department_subject(effective_dept, merged_facts)
    llm_narrative = (llm_payload or {}).get("formal_narrative")
    if isinstance(llm_narrative, str) and llm_narrative.strip():
        formal_narrative = _ensure_clarified_facts_in_narrative(
            llm_narrative.strip(),
            merged_facts,
            explicit_values,
        )
    else:
        formal_narrative = _build_formal_narrative(effective_dept, merged_facts, raw_narrative)

    relief_prayer = (llm_payload or {}).get("formal_relief") or _build_relief_prayer(effective_dept, merged_facts)

    limit = int(effective_dept.get("portal_description_limit", 2000))
    safe_desc = formal_narrative[:limit]

    spoken_summary = (llm_payload or {}).get("plain_summary") or _build_localized_summary(
        resolved_lang, effective_dept, merged_facts, statutes
    )
    spoken_summary_en = (llm_payload or {}).get("english_summary") or _build_english_summary(
        effective_dept, merged_facts, statutes
    )

    portal_url_out = effective_dept.get("portal_url")
    portal_name_out = str(effective_dept.get("portal") or "CPGRAMS / Official Portal")
    submission_steps = build_submission_instructions(
        authority_resolution=p2_auth,
        portal_url=portal_url_out,
        portal_name=portal_name_out,
        helpline=effective_dept.get("helpline"),
    )
    draft_disclaimer = (
        "Prepared via NyayaDoot as a citizen reference draft only. NyayaDoot has NOT submitted "
        "this complaint to any government authority."
    )

    portal_kit = {
        "target_portal": portal_name_out,
        "portal_url": portal_url_out,
        "portal_verification_status": p2_auth.get("verification_status", effective_dept.get("verification_status", "verified_umbrella_only")),
        "verification_label": p2_auth.get("verification_label", effective_dept.get("verification_label", "Official Portal")),
        "submission_instructions": submission_steps,
        "draft_disclaimer": draft_disclaimer,
        "sla_days": effective_dept.get("sla_days", 30),
        "escalation_authority": effective_dept.get("escalation_authority"),
        "urgent_banner": effective_dept.get("urgent_banner"),
        "helpline": effective_dept.get("helpline"),
        "authority_confidence": p2_auth.get("authority_confidence"),
        "resolution_status": p2_auth.get("resolution_status"),
        "candidate_authorities": p2_auth.get("candidate_authorities", []),
        "jurisdiction_missing": p2_auth.get("jurisdiction_missing", []),
        "clarification_questions": p2_auth.get("clarification_questions", []),
        "character_limit": limit,
        "character_count": len(safe_desc),
        "character_safe_description": safe_desc,
        "copy_fields": _build_portal_copy_fields(effective_dept, merged_facts, formal_subject, safe_desc),
        "attachments": effective_dept.get("attachments", []),
    }

    formal_complaint = {
        "template": effective_dept.get("pdf_template", "generic"),
        "complaint_title": formal_subject,
        "complaint_domain": p2_class.get("domain_name"),
        "complaint_category": p2_class.get("category_name") or effective_dept.get("short_title"),
        "complaint_issue_type": p2_class.get("issue_type_name"),
        "sub_issue": p2_class.get("sub_issue"),
        "addressee": effective_dept.get("addressee_title", effective_dept.get("name")),
        "department_name": effective_dept.get("name"),
        "subject": formal_subject,
        "statement_of_facts": formal_narrative,
        "relief_sought": relief_prayer,
        "details": merged_facts,
        "verified_statutes": statutes,
        "attachments": effective_dept.get("attachments", []),
        "jurisdiction": p2_juris,
        "authority_resolution": {
            "selected_authority_id": p2_auth.get("selected_authority_id"),
            "resolution_status": p2_auth.get("resolution_status"),
            "verification_status": p2_auth.get("verification_status"),
            "verification_label": p2_auth.get("verification_label"),
            "authority_confidence": p2_auth.get("authority_confidence"),
            "explanation": p2_auth.get("explanation"),
        } if p2_auth else None,
        "portal_url": portal_url_out,
        "submission_instructions": submission_steps,
        "draft_disclaimer": draft_disclaimer,
    }

    portal_autofill = {
        "target_portal": effective_dept.get("portal"),
        "portal_url": effective_dept.get("portal_url"),
        "grievance_category": category,
        "ministry_or_department": effective_dept.get("name"),
        "complainant_name": merged_facts.get("complainant_name") or "Citizen Applicant",
        "applicant_age": merged_facts.get("age") or "Not specified",
        "location_ward_district": merged_facts.get("location") or "To be confirmed",
        "pending_duration": merged_facts.get("duration") or "To be confirmed",
        "amount_involved": merged_facts.get("amount") or "N/A",
        "subject": formal_subject,
        "escalation_authority": effective_dept.get("escalation_authority"),
        "expected_sla_days": effective_dept.get("sla_days", 30),
    }

    return {
        "department": effective_dept,
        "statutes": statutes,
        "spoken_summary": spoken_summary,
        "spoken_summary_en": spoken_summary_en,
        "formal_complaint": formal_complaint,
        "portal_kit": portal_kit,
        "portal_autofill": portal_autofill,
    }


def analyze_grievance(
    text: str,
    language: str = "en-IN",
    complainant_name: str | None = None,
    location: str | None = None,
    duration: str | None = None,
    selected_department_id: str | None = None,
    field_values: dict[str, str] | None = None,
    skip_clarify: bool = False,
    selected_category_id: str | None = None,
    selected_authority_id: str | None = None,
) -> dict[str, Any]:
    """Convert raw spoken narrative into a verified, department-specific structured grievance."""
    cleaned = " ".join(text.strip().split())
    resolved_lang = _resolve_text_language(cleaned, language)
    lang_cfg = LANGUAGE_PROMPTS.get(resolved_lang, LANGUAGE_PROMPTS["en-IN"])

    explicit_overrides: dict[str, str] = {}
    if field_values:
        for k, v in field_values.items():
            if isinstance(v, str) and v.strip():
                explicit_overrides[k] = v.strip()
    if complainant_name and complainant_name.strip():
        explicit_overrides["complainant_name"] = complainant_name.strip()
    if location and location.strip():
        explicit_overrides["location"] = location.strip()
    if duration and duration.strip():
        explicit_overrides["duration"] = duration.strip()

    # 1. Local weighted KB ranking (always computed for ground-truth candidates)
    ranked = rank_departments(cleaned, top_k=3) if len(cleaned) >= 10 else []

    retry_check = _detect_retry_issue(cleaned, ranked)
    if retry_check and not selected_department_id and not explicit_overrides:
        retry_type, msg_key = retry_check
        return {
            "needs_retry": True,
            "retry_type": retry_type,
            "retry_reason": lang_cfg.get(msg_key, lang_cfg["short_retry"]),
            "language": resolved_lang,
            "detected_language": resolved_lang,
            "detected_language_label": get_language_label(resolved_lang),
        }

    llm_result = _try_llm_extract(
        cleaned,
        "auto" if language == "auto" else resolved_lang,
        selected_department_id,
        field_values=explicit_overrides,
    )
    if language == "auto" and llm_result:
        det_lang = _normalize_lang(llm_result.get("detected_language"))
        if det_lang:
            resolved_lang = det_lang
            lang_cfg = LANGUAGE_PROMPTS.get(resolved_lang, LANGUAGE_PROMPTS["en-IN"])
    analysis_engine = llm_result.get("_engine", "local-verified-kb") if llm_result else "local-verified-kb"

    # 2. Resolve department selection (user tap override > LLM valid ID > local top-1 / general legal)
    dept, confidence, needs_disambiguation, candidate_departments = _resolve_department_selection(
        ranked=ranked,
        selected_department_id=selected_department_id,
        llm_dept_id=(llm_result or {}).get("department_id"),
        llm_confidence=(llm_result or {}).get("confidence"),
        llm_alternates=(llm_result or {}).get("alternate_department_ids"),
        has_concrete_topic=_has_concrete_complaint_topic(cleaned),
        text=cleaned,
    )
    dept, _ = _apply_custom_routing(dept, llm_result)
    category = dept.get("category", "general_legal_grievance")

    # 3. Extract & merge department-specific facts (explicit overrides win)
    merged_facts, incident_dates = _merge_facts(
        cleaned_narrative=cleaned,
        llm_fields=(llm_result or {}).get("extracted_fields"),
        explicit_values=explicit_overrides,
    )
    field_confidence, low_confidence_fields = _compute_field_confidence(merged_facts, cleaned, llm_result)

    # 4. Identify ONLY missing mandatory fields (skipped if skip_clarify=True)
    llm_question_map: dict[str, tuple[str, str | None]] = {}
    if llm_result and isinstance(llm_result.get("missing_field_questions"), list):
        for item in llm_result["missing_field_questions"]:
            if isinstance(item, dict) and item.get("field_key") and item.get("question_in_user_language"):
                llm_question_map[item["field_key"]] = (
                    str(item["question_in_user_language"]).strip(),
                    str(item.get("question_in_english") or "").strip() or None,
                )

    clarifying_questions = (
        []
        if skip_clarify
        else _build_clarifying_questions(
            dept=dept,
            merged_facts=merged_facts,
            resolved_lang=resolved_lang,
            llm_question_map=llm_question_map,
            include_core=False,
            limit=3,
        )
    )

    # 5. Evaluate Phase 2 hierarchical taxonomy, jurisdiction, and deterministic authority resolution
    phase2 = evaluate_phase2_pipeline(
        text=cleaned,
        known_facts=merged_facts,
        llm_payload=llm_result,
        selected_department_id=selected_department_id,
        selected_category_id=selected_category_id,
        selected_authority_id=selected_authority_id,
        has_concrete_topic=_has_concrete_complaint_topic(cleaned),
    )
    if selected_category_id:
        dept = legacy_dept_for_category(phase2["classification"]["category_id"])
        category = dept.get("category", category)
        confidence = phase2["classification"]["classification_confidence"]
        needs_disambiguation = bool(phase2["classification"]["needs_clarification"])

    # 6. Formal Subject, Narrative & Dual Output
    draft = _build_draft_payload(
        dept=dept,
        merged_facts=merged_facts,
        raw_narrative=cleaned,
        resolved_lang=resolved_lang,
        llm_payload=llm_result,
        explicit_values=explicit_overrides,
        phase2=phase2,
    )

    return {
        "needs_retry": False,
        "taxonomy_version": TAXONOMY_VERSION,
        "analysis_engine": analysis_engine,
        "fallback_from": (llm_result or {}).get("_fallback_from"),
        "language": resolved_lang,
        "detected_language": resolved_lang,
        "detected_language_label": get_language_label(resolved_lang),
        "category": category,
        "classification": phase2["classification"],
        "jurisdiction": phase2["jurisdiction"],
        "authority_resolution": phase2["authority_resolution"],
        "confidence": confidence,
        "low_confidence_warning": confidence < 0.62,
        "needs_disambiguation": needs_disambiguation,
        "disambiguate_prompt": lang_cfg["disambiguate_voice"],
        "disambiguate_prompt_en": LANGUAGE_PROMPTS["en-IN"]["disambiguate_voice"],
        "confirm_prompt": lang_cfg["confirm_ask"],
        "next_step_voice": lang_cfg["next_step_voice"],
        "candidate_departments": candidate_departments,
        "department": draft["department"],
        "verified_statutes": draft["statutes"],
        "incident_dates": incident_dates,
        "field_confidence": field_confidence,
        "low_confidence_fields": low_confidence_fields,
        "extracted_facts": {
            "complainant_name": merged_facts.get("complainant_name"),
            "age": merged_facts.get("age"),
            "location": merged_facts.get("location"),
            "duration": merged_facts.get("duration"),
            "amount": merged_facts.get("amount"),
            "incident_date": merged_facts.get("incident_date"),
            "raw_narrative": cleaned,
            "fields": merged_facts,
        },
        "clarifying_questions": clarifying_questions,
        "spoken_summary": draft["spoken_summary"],
        "spoken_summary_en": draft["spoken_summary_en"],
        "formal_complaint": draft["formal_complaint"],
        "portal_kit": draft["portal_kit"],
        "portal_autofill": draft["portal_autofill"],
    }


def _needle_matches(needle: str, blob: str) -> bool:
    """Match ASCII needles on word boundaries so 'language'/'leakage' never match 'age'."""
    if needle.isascii():
        return bool(re.search(rf"\b{re.escape(needle)}\b", blob))
    return needle in blob


def _detect_last_asked_field(
    history: list[dict[str, Any]],
    candidate_questions: list[dict[str, Any]],
) -> str | None:
    """Infer which field the previous agent turn asked for, ignoring welcome greetings."""
    for turn in reversed(history):
        if str(turn.get("role", "")).lower() not in {"agent", "assistant"}:
            continue
        q_blob = f"{turn.get('text_local', '')} {turn.get('text_en', '')}".lower()
        if any(
            w in q_blob
            for w in (
                "tell me what problem you're facing",
                "आपको क्या समस्या है",
                "अपनी किसी भी भाषा में बोलकर बताइए",
            )
        ):
            return None
        checks: list[tuple[str, tuple[str, ...]]] = [
            ("complainant_name", ("full name", "your name", "पूरा नाम", "आपका नाम", "పేరు", "পুরো নাম", "पूर्ण नाव", "முழுப் பெயர்")),
            ("age", ("age", "how old", "उम्र", "उमर", "आयु", "వయస్సు", "বয়স", "वय", "வயது", "ವಯಸ್ಸು")),
            ("location", ("district", "ward", "address", "locality", "जिला", "जिल्हा", "జిల్లా", "জেলা", "प्रभाग", "வार्ड")),
            ("consumer_no", ("consumer", "ca number", "बिजली बिल", "కరెంట్")),
            ("utr_number", ("utr", "transaction reference")),
            ("first_complaint_date", ("first complain", "पहली शिकायत", "మొదటి ఫిర్యాదు", "30-day", "30 दिन")),
            ("bank_name", ("bank", "nbfc", "बैंक", "बँक", "బ్యాంక్", "ব্যাংক")),
            ("fraud_type", ("scam happen", "धोखाधड़ी", "మోసం")),
            ("incident_datetime", ("exact date and time", "सही समय", "ఖచ్చితమైన సమయం")),
            ("suspect_details", ("fraudster", "धोखेबाज", "మోసగాడి")),
            ("ration_card_no", ("ration card", "राशन कार्ड", "రేషన్ కార్డు")),
            ("dealer_name", ("dealer", "कोटेदार", "डीलर", "డీలర్")),
            ("job_card_no", ("job card", "जॉब कार्ड", "జాబ్ కార్డ్")),
            ("days_worked", ("days did you work", "कितने दिन काम", "ఎన్ని రోజులు")),
            ("employer_name", ("panchayat", "contractor", "ठेकेदार", "పంచాయతీ")),
            ("police_station", ("police station", "thana", "थाने", "పోలీస్ స్టేషన్")),
            ("refusal_date", ("refuse", "मना किया", "నిరాకరించింది")),
            ("hospital_name", ("hospital", "अस्पताल", "ఆసుపత్రి", "হাসপাতাল")),
            ("pmjay_id", ("ayushman", "pm-jay", "आयुष्मान")),
            ("certificate_type", ("certificate", "प्रमाण पत्र", "సర్టిఫికేట్")),
            ("application_no", ("application", "acknowledgement", "पावती", "अर्ज")),
            ("company_name", ("seller", "company", "कंपनी")),
            ("target_authority", ("public authority", "pio", "कार्यालय")),
            ("duration", ("how many days or months", "दिनों या महीनों", "ఎన్ని రోజులు", "since when")),
            ("incident_date", ("on what date", "किस तारीख", "ఏ తేదీన")),
        ]
        for field_key, needles in checks:
            if any(_needle_matches(n, q_blob) for n in needles):
                return field_key
        break
    return candidate_questions[0]["field"] if candidate_questions else None


def _build_empathetic_turn_reply(
    lang_code: str,
    dept: dict[str, Any] | None,
    newly_extracted: list[dict[str, str]],
    next_q: dict[str, Any] | None,
    is_disambig: bool,
    ready_to_draft: bool,
) -> tuple[str, str]:
    """Compose an empathetic bilingual reply explaining department/facts + next question."""
    dept_name = (dept.get("short_title") or dept.get("name")) if dept else "the right civic office"
    sla = dept.get("sla_days", 30) if dept else 30
    saved_summary_en = (
        f" Saved details: {', '.join(f'{x['label']}: {x['value']}' for x in newly_extracted)}."
        if newly_extracted
        else ""
    )

    if is_disambig:
        local = LANGUAGE_PROMPTS.get(lang_code, LANGUAGE_PROMPTS["en-IN"])["disambiguate_voice"]
        en = "Your grievance matches more than one department. Please select the best matching authority card below so I can route your petition accurately."
        return local, en

    if dept is None and not ready_to_draft:
        en = (
            f"I hear you.{saved_summary_en} Could you tell me what specific issue you are facing "
            "(for example, electricity shortage, water, pension, ration, banking, police, or hospital)?"
        ).strip()
        no_dept_local = {
            "hi-IN": "मैं आपकी बात समझ रहा हूँ। कृपया बताएं कि आपकी समस्या किस विषय से जुड़ी है (जैसे बिजली कटौती, पानी, पेंशन, राशन, बैंक या पुलिस)?",
            "bho-IN": "हम रउआ बात समझत बानी। कृपया बताईं कि दिक्कत कवन चीज के बा (जइसे बिजली, पानी, पेंशन, राशन भा बैंक)?",
            "te-IN": "మీరు చెప్పేది నాకు అర్థమైంది. దయచేసి మీ సమస్య ఏమిటో స్పష్టంగా చెప్పండి (ఉదాహరణకు కరెంట్, నీరు, పెన్షన్, రేషన్ లేదా బ్యాంక్)?",
            "bn-IN": "আমি আপনার কথা বুঝতে পারছি। অনুগ্রহ করে জানান আপনার সমস্যাটি কী বিষয়ক (যেমন বিদ্যুৎ, জল, পেনশন, রেশন বা ব্যাংক)?",
            "mr-IN": "तुमचे म्हणणे मला समजले. कृपया तुमची नेमकी समस्या कोणती आहे ते सांगा (उदा. वीजपुरवठा, पाणी, पेन्शन, रेशन किंवा बँक)?",
            "ta-IN": "உங்கள் பேச்சு புரிகிறது. உங்கள் பிரச்சனை எதைப் பற்றியது என்று சொல்லுங்கள் (உதா. மின்சாரம், தண்ணீர், பென்ஷன், ரேஷன்)?",
            "kn-IN": "ನಿಮ್ಮ ಮಾತು ಅರ್ಥವಾಯಿತು. ದಯವಿಟ್ಟು ನಿಮ್ಮ ಸಮಸ್ಯೆ ಯಾವುದಕ್ಕೆ ಸಂಬಂಧಿಸಿದೆ ಎಂದು ಹೇಳಿ (ಉದಾ. ವಿದ್ಯುತ್, ನೀರು, ಪಿಂಚಣಿ, ರೇಷನ್)?",
        }
        return no_dept_local.get(lang_code, en), en

    if ready_to_draft:
        en = (
            f"Thank you!{saved_summary_en} Everything needed for {dept_name} (SLA: {sla} days) is now ready. "
            "I have drafted your formal legal petition and portal kit."
        )
        templates = {
            "hi-IN": f"धन्यवाद! आपकी सभी आवश्यक जानकारी '{dept_name}' (समय-सीमा: {sla} दिन) के लिए सहेज ली गई है। आपका औपचारिक कानूनी आवेदन और पोर्टल फ़ॉर्म तैयार है।",
            "bho-IN": f"धन्यवाद! राउर सगरी जरूरी जानकारी '{dept_name}' ({sla} दिन के नियम) खातिर सेव हो गइल बा। अब राउर अर्जी आ पोर्टल फॉर्म तैयार बा।",
            "te-IN": f"ధన్యవాదాలు! '{dept_name}' (గడువు: {sla} రోజులు) కోసం అవసరమైన వివరాలు అన్నీ సేవ్ చేయబడ్డాయి. మీ అధికారిక ఫిర్యాదు డ్రాఫ్ట్ మరియు పోర్టల్ వివరాలు సిద్ధంగా ఉన్నాయి.",
            "bn-IN": f"ধন্যবাদ! '{dept_name}' (সময়সীমা: {sla} দিন)-এর জন্য প্রয়োজনীয় সব তথ্য সংরক্ষণ করা হয়েছে। আপনার আনুষ্ঠানিক অভিযোগপত্র ও পোর্টাল ফর্ম প্রস্তুত।",
            "mr-IN": f"धन्यवाद! '{dept_name}' (मुदत: {sla} दिवस) साठी आवश्यक सर्व माहिती जतन केली आहे. तुमचा अधिकृत तक्रार अर्ज आणि पोर्टल माहिती तयार आहे.",
            "ta-IN": f"நன்றி! '{dept_name}' (காலக்கெடு: {sla} நாட்கள்) க்கான அனைத்து விவரங்களும் சேமிக்கப்பட்டுள்ளன. உங்கள் அதிகாரப்பூர்வ மனு தயாராக உள்ளது.",
            "kn-IN": f"ಧನ್ಯವಾದಗಳು! '{dept_name}' (ಅವಧಿ: {sla} ದಿನಗಳು) ಗಾಗಿ ಅಗತ್ಯವಿರುವ ಎಲ್ಲಾ ವಿವರಗಳನ್ನು ಉಳಿಸಲಾಗಿದೆ. ನಿಮ್ಮ ಅಧಿಕೃತ ದೂರು ಅರ್ಜಿ ಸಿದ್ಧವಾಗಿದೆ.",
        }
        return templates.get(lang_code, en), en

    q_local = next_q["prompt"] if next_q else ""
    q_en = next_q.get("prompt_en") or q_local if next_q else ""
    en = (
        f"I hear your concern.{saved_summary_en} I have matched this to {dept_name} "
        f"(standard redressal timeline: {sla} days). To strengthen your formal petition: {q_en}"
    ).strip()

    local_acks = {
        "hi-IN": f"मैं आपकी समस्या समझ रहा हूँ। आपकी शिकायत '{dept_name}' (निपटारा समय-सीमा: {sla} दिन) के अंतर्गत आती है। आपका आवेदन मजबूत बनाने के लिए: {q_local}",
        "bho-IN": f"हम रउआ परेशानी समझत बानी। ई मामला '{dept_name}' (समय-सीमा: {sla} दिन) में आवेला। फॉर्म पूरा करे खातिर बता दीं: {q_local}",
        "te-IN": f"మీ సమస్య నాకు అర్థమైంది. ఇది '{dept_name}' (పరిష్కార గడువు: {sla} రోజులు) పరిధిలోకి వస్తుంది. మీ దరఖాస్తును పూర్తి చేయడానికి: {q_local}",
        "bn-IN": f"আপনার সমস্যাটি আমি বুঝতে পারছি। এটি '{dept_name}' (সমাধানের সময়সীমা: {sla} দিন)-এর আওতায় পড়ে। আবেদনটি সম্পূর্ণ করতে: {q_local}",
        "mr-IN": f"तुमची अडचण मला समजली आहे. ही तक्रार '{dept_name}' (मुदत: {sla} दिवस) अंतर्गत येते. अर्ज पूर्ण करण्यासाठी: {q_local}",
        "ta-IN": f"உங்கள் பிரச்சனையை நான் புரிந்துகொள்கிறேன். இது '{dept_name}' (தீர்வு காலம்: {sla} நாட்கள்) கீழ் வருகிறது. விண்ணப்பத்தை முழுமையாக்க: {q_local}",
        "kn-IN": f"ನಿಮ್ಮ ಸಮಸ್ಯೆ ನನಗೆ ಅರ್ಥವಾಗಿದೆ. ಇದು '{dept_name}' (ಪರಿಹಾರ ಅವಧಿ: {sla} ದಿನಗಳು) ವ್ಯಾಪ್ತಿಗೆ ಬರುತ್ತದೆ. ಅರ್ಜಿಯನ್ನು ಪೂರ್ಣಗೊಳಿಸಲು: {q_local}",
    }
    return local_acks.get(lang_code, en), en


def _build_agent_llm_prompt(
    user_text: str | None,
    language_hint: str,
    history: list[dict[str, Any]],
    known_facts: dict[str, str],
    selected_department_id: str | None,
    force_draft: bool,
    from_audio: bool = False,
) -> str:
    dept_catalog = [
        {
            "id": d["id"],
            "name": d["name"],
            "short_title": d.get("short_title", d["name"]),
            "description": d.get("description", ""),
            "category": d["category"],
            "sla_days": d.get("sla_days", 30),
            "portal": d.get("portal"),
            "required_fields": [
                {"key": rf["key"], "label": rf["label"]}
                for rf in d.get("required_fields", [])
                if not rf.get("optional_for_prompt")
            ],
        }
        for d in [*DEPARTMENTS, GENERAL_LEGAL_DEPT]
    ]
    supported_list = ", ".join(SUPPORTED_LANGUAGE_CODES)
    lang_line = (
        f"auto-detect ANY Indian language from: {supported_list} (including Romanized/code-mixed Indian speech like Tenglish/Hinglish/Tanglish)"
        if language_hint == "auto"
        else language_hint
    )
    compact_history = history[-10:]
    user_turn_block = (
        "Transcribe the attached citizen audio carefully FIRST into user_transcript_local & user_transcript_en."
        if from_audio
        else f"Latest citizen message: {user_text or '(Force draft requested)'}"
    )
    return (
        "You are NyayaDoot, a universal empathetic Indian legal & civic voice assistant capable of handling ANY legal, civil, criminal, consumer, tenancy, employment, property, family, municipal, or statutory complaint.\n"
        "Choose a specialized department_id below if the issue clearly fits it. For ANY OTHER legal or civic issue outside those 12 specialized templates "
        "(e.g., landlord security deposit / eviction, private employer unpaid salary / harassment, road potholes / encroachment / noise, pure stormwater / rainwater stagnation, cheque bounce u/s 138 NI Act, builder / RERA delay, general criminal/theft complaint, traffic/tax/education/telecom/railway dispute, etc.), "
        "use department_id='dept_general_legal' and fill custom_routing with the exact Indian legal authority, laws, portal, and helpline.\n"
        "Domain boundary & disambiguation rules:\n"
        "- 'dept_municipal_water' is ONLY for drinking water supply, leaking water pipelines, sewage/blocked drains, or garbage/sanitation — NEVER route exposed electrical wires, damaged electric poles, streetlights, or potholes to 'dept_municipal_water'.\n"
        "- Exposed electrical wires, damaged electrical poles, streetlights, burnt transformers, meters, and power outages belong to 'dept_electricity'.\n"
        "- Pure stagnant rainwater or road stormwater without drinking-water supply or sewer mention belongs to 'dept_general_legal' (Municipal Stormwater Drainage / Engineering).\n"
        "- When a complaint about dirty water or water accumulation outside a residence is ambiguous (could be drinking-water pipe leak / municipal sewer vs stormwater / road drainage), set needs_disambiguation=true, confidence <= 0.56, alternate_department_ids=['dept_municipal_water','dept_general_legal'], and ask which one it is.\n"
        "- Never invent government portal URLs or helplines; NyayaDoot resolves verified official authorities deterministically from its registry.\n"
        f"Hierarchical Taxonomy Categories: {json.dumps(prompt_taxonomy_catalog(), ensure_ascii=False)}\n"
        f"Legacy Departments: {json.dumps(dept_catalog, ensure_ascii=False)}\n"
        f"Language requirement: {lang_line}\n"
        f"Conversation history so far: {json.dumps(compact_history, ensure_ascii=False)}\n"
        f"Already collected known_facts (preserve unless corrected; never re-ask these or facts answered in history): {json.dumps(known_facts, ensure_ascii=False)}\n"
        f"User-selected department_id (only lock if explicitly chosen by user, otherwise re-evaluate from conversation): {selected_department_id or 'None'}\n"
        f"force_draft requested: {force_draft}\n"
        f"{user_turn_block}\n\n"
        "Respond empathetically and smartly in the citizen's language: acknowledge their specific legal or civic issue, "
        "name the appropriate Indian authority/court/forum and statutory basis, extract any new facts (complainant_name, age, location, duration, amount, incident_date, opposite_party, reference_no, and relevant domain facts), "
        "and ask ONLY ONE context-aware next question tailored to THAT specific legal issue (in warm, everyday spoken style of detected_language for reply_local, "
        "while keeping formal_subject, formal_narrative, and formal_relief in crisp formal English).\n"
        "If the citizen has NOT yet mentioned what kind of problem they are facing (e.g. only said 'I have a problem in my ward'), set department_id=null, confidence=0.2, needs_disambiguation=false, and ask what issue they need help with.\n"
        "Strict extraction rules:\n"
        "- Only include a key in extracted_fields if the citizen EXPLICITLY stated it in this turn; NEVER copy a grievance sentence into age, name, or amount.\n"
        "- Strip ALL conversational filler/intros from extracted_fields: e.g. from 'My name is Mukesh', 'I am Mukesh', or 'Mera naam Mukesh hai' extract ONLY 'Mukesh' (never 'My name is Mukesh').\n"
        "- age MUST be a plain integer string like '35' (omit age if not explicitly stated).\n"
        "- Do NOT populate incident_date from a pending duration like '3 days' (put '3 days' in duration only, unless an actual transaction/incident date was stated).\n"
        "- Fix obvious speech-to-text phonetic errors in Indian civic terms/addresses (e.g. 'VOD No. 14' / 'word no 14' -> 'Ward No. 14', 'kample locha' -> 'complaint lodge').\n"
        "- For extracted_fields['location'], preserve BOTH ward number AND specific ward/colony/area/city name in clean capitalized English (e.g. 'Ward No. 14, Kukatpally', 'Banjara Hills Ward', 'Kankarbagh, Patna'); if a ward number was already in known_facts and the citizen now adds the ward/area name, merge them.\n"
        "- Format extracted_fields['complainant_name'] and extracted_fields['location'] in clean, properly capitalized English/Roman script (e.g. 'Mukesh Kumar', 'Ward No. 14, Kukatpally').\n"
        "If core/mandatory facts for that legal issue are collected OR force_draft=true (when grievance topic is known), set ready_to_draft=true.\n"
        "Return ONLY valid JSON with these keys:\n"
        f"- detected_language (string in {supported_list})\n"
        "- user_transcript_local (string)\n"
        "- user_transcript_en (concise faithful English translation of user turn)\n"
        "- category_id (string from Hierarchical Taxonomy Categories, or null if topic not yet stated)\n"
        "- issue_type_id (matching issue_types[].id inside that category, or null)\n"
        "- department_id (matching legacy_department_id from list including 'dept_general_legal', or null if topic not yet stated)\n"
        "- classification_confidence (float 0.0-1.0)\n"
        "- confidence (float 0.0-1.0)\n"
        "- needs_disambiguation (boolean)\n"
        "- alternate_category_ids (array of up to 2 plausible category_ids if ambiguous)\n"
        "- alternate_department_ids (array of up to 2 plausible legacy IDs if ambiguous)\n"
        "- location_details (object {state, district, municipality, ward, road_ownership} extracted strictly from user speech; null if absent)\n"
        "- custom_routing (if department_id=='dept_general_legal' and category_id=='cat_general_legal': object {authority_name, addressee_title, portal_name, portal_url, escalation_authority, helpline_number, helpline_label, sla_days, attachments [array], applicable_laws [array of {act, section, summary, verified_source}]}, else null)\n"
        "- extracted_fields (object of string key->value extracted from latest turn; never invent values)\n"
        "- reply_local (detailed empathetic reply + the ONE next question in detected_language; warm & helpful)\n"
        "- reply_en (same detailed empathetic reply + next question in English)\n"
        "- ready_to_draft (boolean)\n"
        "- plain_summary (if ready_to_draft=true: 2 sentence summary in detected_language, else null)\n"
        "- english_summary (if ready_to_draft=true: 2 sentence summary in English, else null)\n"
        "- formal_subject (if ready_to_draft=true: formal English subject line tailored to the exact legal issue, else null)\n"
        "- formal_narrative (if ready_to_draft=true: formal English Statement of Facts incorporating all known_facts & history, else null)\n"
        "- formal_relief (if ready_to_draft=true: formal English Prayer / Relief Sought tailored to the exact legal issue, else null)\n"
    )


def _run_gemini_multimodal_turn(
    audio_bytes: bytes,
    content_type: str,
    language_hint: str,
    history: list[dict[str, Any]],
    known_facts: dict[str, str],
    selected_department_id: str | None,
    force_draft: bool,
) -> dict[str, Any] | None:
    """Single-call Gemini multimodal audio transcription + autonomous turn reasoning."""
    global _GEMINI_COOLDOWN_UNTIL
    gemini_key = _clean_api_key("GEMINI_API_KEY")
    if not gemini_key or time.monotonic() < _GEMINI_COOLDOWN_UNTIL:
        return None
    prompt = _build_agent_llm_prompt(
        user_text=None,
        language_hint=language_hint,
        history=history,
        known_facts=known_facts,
        selected_department_id=selected_department_id,
        force_draft=force_draft,
        from_audio=True,
    )
    try:
        b64_audio = base64.b64encode(audio_bytes).decode("ascii")
        clean_mime = content_type.split(";")[0].strip() or "audio/webm"
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={gemini_key}"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": clean_mime, "data": b64_audio}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.15, "responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=18) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw = (data["candidates"][0]["content"]["parts"][0].get("text") or "").strip()
            parsed = _extract_json_object(raw)
            if not isinstance(parsed, dict) or not (parsed.get("reply_local") or parsed.get("reply_en")):
                raise ValueError("Invalid Gemini multimodal turn response")
            parsed["_engine"] = "gemini-multimodal"
            return parsed
    except _HTTP_CALL_EXCEPTIONS as exc:
        _log_provider_error("gemini:multimodal", exc)
        _GEMINI_COOLDOWN_UNTIL = time.monotonic() + _GEMINI_COOLDOWN_SECONDS
        return None


def _try_llm_agent_turn(
    user_text: str,
    language_hint: str,
    history: list[dict[str, Any]],
    known_facts: dict[str, str],
    selected_department_id: str | None,
    force_draft: bool,
) -> dict[str, Any] | None:
    prompt = _build_agent_llm_prompt(
        user_text=user_text,
        language_hint=language_hint,
        history=history,
        known_facts=known_facts,
        selected_department_id=selected_department_id,
        force_draft=force_draft,
        from_audio=False,
    )
    return _call_llm_json(
        prompt,
        validator=lambda p: bool(p.get("reply_local") or p.get("reply_en")),
    )


def run_agent_turn(
    text: str | None = None,
    audio_bytes: bytes | None = None,
    filename: str = "turn.webm",
    content_type: str = "audio/webm",
    language: str = "auto",
    history: list[dict[str, Any]] | None = None,
    known_facts: dict[str, str] | None = None,
    selected_department_id: str | None = None,
    force_draft: bool = False,
    wispr_flow_mode: bool = False,
    selected_category_id: str | None = None,
    selected_authority_id: str | None = None,
) -> dict[str, Any]:
    """Execute one autonomous multi-turn intake turn (LLM multimodal/text with deterministic zero-key fallback)."""
    hist = list(history or [])
    prior_facts: dict[str, str] = {
        str(k): str(v).strip()
        for k, v in (known_facts or {}).items()
        if v is not None and str(v).strip()
    }
    raw_text = _clean_civic_transcript(text or "")
    lang_hint = language if language == "auto" else (_normalize_lang(language) or "auto")

    # Preserve previously detected language when a user sends a short answer (e.g., "54" or a name)
    prior_lang = None
    if lang_hint == "auto":
        for prev in reversed(hist):
            explicit_prev = _normalize_lang(prev.get("lang_code") or prev.get("detected_language"))
            if explicit_prev and explicit_prev != "en-IN":
                prior_lang = explicit_prev
                break
            if prev.get("role") == "user" and prev.get("text_local"):
                inferred_prev = _infer_text_language(str(prev["text_local"]))
                if inferred_prev != "en-IN":
                    prior_lang = inferred_prev
                    break

    llm_turn: dict[str, Any] | None = None
    stt_engine: str | None = None

    # 1. Handle audio turn when text is absent
    if not raw_text and audio_bytes:
        if len(audio_bytes) < 400:
            fallback_lang = prior_lang or (lang_hint if lang_hint != "auto" else "en-IN")
            msg_local = LANGUAGE_PROMPTS.get(fallback_lang, LANGUAGE_PROMPTS["en-IN"])["short_retry"]
            msg_en = LANGUAGE_PROMPTS["en-IN"]["short_retry"]
            return {
                "needs_retry": True,
                "retry_reason": msg_local,
                "detected_language": fallback_lang,
                "detected_language_label": get_language_label(fallback_lang),
                "language": fallback_lang,
                "user_transcript_local": "",
                "user_transcript_en": "",
                "reply_local": msg_local,
                "reply_en": msg_en,
                "newly_extracted": [],
                "known_facts": prior_facts,
                "department": get_department_by_id(selected_department_id),
                "confidence": 0.0,
                "needs_disambiguation": False,
                "candidate_departments": [],
                "ready_to_draft": False,
                "analysis_engine": "audio-too-short",
            }

        preferred_llm = os.getenv("LLM_PROVIDER", "").strip().lower()
        sarvam_key = _clean_api_key("SARVAM_API_KEY")
        use_gemini_multimodal = (
            not wispr_flow_mode
            and bool(_clean_api_key("GEMINI_API_KEY"))
            and (
                preferred_llm == "gemini"
                or (not sarvam_key and preferred_llm not in {"sarvam", "groq", "openai"})
            )
        )
        if use_gemini_multimodal:
            llm_turn = _run_gemini_multimodal_turn(
                audio_bytes=audio_bytes,
                content_type=content_type,
                language_hint=lang_hint,
                history=hist,
                known_facts=prior_facts,
                selected_department_id=selected_department_id,
                force_draft=force_draft,
            )
            if llm_turn:
                raw_text = _sanitize_stt_transcript(str(llm_turn.get("user_transcript_local") or ""))
                if raw_text:
                    stt_engine = "gemini-multimodal"
                else:
                    llm_turn = None

        if not raw_text:
            stt = transcribe_audio_bytes(
                audio_bytes=audio_bytes,
                filename=filename,
                content_type=content_type,
                language=lang_hint,
            )
            if stt.get("ok") and stt.get("transcript"):
                raw_text = _clean_civic_transcript(str(stt["transcript"]))
                stt_engine = str(stt.get("engine") or "stt")
                if lang_hint == "auto" and stt.get("detected_language"):
                    lang_hint = _normalize_lang(stt["detected_language"]) or "auto"
            elif not force_draft:
                fallback_lang = prior_lang or (lang_hint if lang_hint != "auto" else "en-IN")
                retry_msg = str(stt.get("message") or LANGUAGE_PROMPTS["en-IN"]["short_retry"])
                return {
                    "needs_retry": True,
                    "retry_reason": retry_msg,
                    "detected_language": fallback_lang,
                    "detected_language_label": get_language_label(fallback_lang),
                    "language": fallback_lang,
                    "user_transcript_local": "",
                    "user_transcript_en": "",
                    "reply_local": retry_msg,
                    "reply_en": retry_msg,
                    "newly_extracted": [],
                    "known_facts": prior_facts,
                    "department": get_department_by_id(selected_department_id),
                    "confidence": 0.0,
                    "needs_disambiguation": False,
                    "candidate_departments": [],
                    "ready_to_draft": False,
                    "analysis_engine": stt.get("engine", "stt-unavailable"),
                }

    # Combine prior citizen turns + latest turn so department/narrative context never resets mid-session
    prior_user_texts = [
        str(t.get("text_local") or "").strip()
        for t in hist
        if str(t.get("role", "")).lower() == "user" and str(t.get("text_local") or "").strip()
    ]
    combined_narrative = " ".join([*prior_user_texts, raw_text] if raw_text else prior_user_texts).strip()

    # Determine effective language
    if llm_turn and _normalize_lang(llm_turn.get("detected_language")):
        resolved_lang = _normalize_lang(llm_turn.get("detected_language")) or "en-IN"
    elif lang_hint != "auto":
        resolved_lang = _normalize_lang(lang_hint) or "en-IN"
    elif raw_text:
        inferred_now = _resolve_text_language(raw_text, "auto")
        if inferred_now != "en-IN":
            resolved_lang = inferred_now
        elif prior_lang and len(raw_text.split()) <= 6:
            resolved_lang = prior_lang
        elif prior_lang and not re.search(r"[a-zA-Z]{4,}", raw_text):
            resolved_lang = prior_lang
        else:
            resolved_lang = _resolve_text_language(combined_narrative or raw_text, "auto")
    else:
        resolved_lang = prior_lang or "en-IN"

    # Run text-based LLM agent turn if not already run via multimodal audio
    if llm_turn is None and (raw_text or force_draft):
        prompt_lang_hint = (
            "auto"
            if (language == "auto" and not prior_lang and resolved_lang == "en-IN")
            else resolved_lang
        )
        llm_turn = _try_llm_agent_turn(
            user_text=raw_text or combined_narrative,
            language_hint=prompt_lang_hint,
            history=hist,
            known_facts=prior_facts,
            selected_department_id=selected_department_id,
            force_draft=force_draft,
        )
        if llm_turn and language == "auto":
            det_from_llm = _normalize_lang(llm_turn.get("detected_language"))
            if det_from_llm and not (prior_lang and len(raw_text.split()) <= 6 and det_from_llm == "en-IN"):
                resolved_lang = det_from_llm

    ranked = rank_departments(combined_narrative or raw_text, top_k=3) if len(combined_narrative or raw_text) >= 10 else []

    # First-turn empty/noise protection (before any department/facts exist)
    if not hist and not prior_facts and not selected_department_id and not force_draft:
        retry_check = _detect_retry_issue(raw_text, ranked)
        if retry_check:
            retry_type, msg_key = retry_check
            lang_cfg = LANGUAGE_PROMPTS.get(resolved_lang, LANGUAGE_PROMPTS["en-IN"])
            msg_local = lang_cfg.get(msg_key, lang_cfg["short_retry"])
            msg_en = LANGUAGE_PROMPTS["en-IN"].get(msg_key, LANGUAGE_PROMPTS["en-IN"]["short_retry"])
            return {
                "needs_retry": True,
                "retry_type": retry_type,
                "retry_reason": msg_local,
                "detected_language": resolved_lang,
                "detected_language_label": get_language_label(resolved_lang),
                "language": resolved_lang,
                "user_transcript_local": raw_text,
                "user_transcript_en": raw_text,
                "reply_local": msg_local,
                "reply_en": msg_en,
                "newly_extracted": [],
                "known_facts": prior_facts,
                "department": None,
                "confidence": 0.0,
                "needs_disambiguation": False,
                "candidate_departments": [],
                "ready_to_draft": False,
                "analysis_engine": "retry-check",
            }

    # Resolve department & disambiguation
    narrative_for_match = combined_narrative or raw_text
    has_topic = _has_concrete_complaint_topic(narrative_for_match)
    dept, confidence, needs_disambiguation, candidates = _resolve_department_selection(
        ranked=ranked,
        selected_department_id=selected_department_id,
        llm_dept_id=(llm_turn or {}).get("department_id"),
        llm_confidence=(llm_turn or {}).get("confidence"),
        llm_alternates=(llm_turn or {}).get("alternate_department_ids"),
        has_concrete_topic=has_topic,
        text=narrative_for_match,
    )
    dept, _ = _apply_custom_routing(dept, llm_turn)
    reconciled_override = bool(
        llm_turn
        and llm_turn.get("department_id")
        and dept.get("id") != llm_turn.get("department_id")
    )
    if (
        llm_turn is not None
        and not reconciled_override
        and isinstance(llm_turn.get("needs_disambiguation"), bool)
        and not selected_department_id
    ):
        needs_disambiguation = needs_disambiguation or (bool(llm_turn["needs_disambiguation"]) and confidence < 0.72)
    forced_disambig = bool(needs_disambiguation and not (llm_turn and llm_turn.get("needs_disambiguation")))
    no_topic_yet = (
        not selected_department_id
        and not force_draft
        and not (llm_turn and get_department_by_id(llm_turn.get("department_id")))
        and (not ranked or ranked[0]["score"] == 0)
        and not has_topic
    )
    if force_draft:
        needs_disambiguation = False

    # Merge newly extracted facts cleanly: local regex + LLM fields + slot-filling answer if answering a question
    turn_extracted: dict[str, str] = {}
    if raw_text:
        turn_extracted.update(_extract_local_fields(raw_text))
        rel_dates = _resolve_relative_dates(raw_text, include_durations=False)
        if rel_dates and not turn_extracted.get("incident_date"):
            turn_extracted["incident_date"] = rel_dates[0]

    if llm_turn and isinstance(llm_turn.get("extracted_fields"), dict):
        for k, v in llm_turn["extracted_fields"].items():
            clean_v = str(v).strip() if v is not None else ""
            if clean_v and clean_v.lower() not in {"null", "none", "n/a", "unknown"}:
                if k == "complainant_name":
                    clean_v = _strip_field_filler_local("complainant_name", clean_v)
                    if not clean_v:
                        continue
                if k == "location":
                    clean_v = _strip_field_filler_local("location", clean_v)
                    if not clean_v or _is_vague_location(clean_v):
                        continue
                if k == "age":
                    parsed_age = _strip_field_filler_local("age", clean_v)
                    if not parsed_age:
                        continue
                    clean_v = parsed_age
                turn_extracted[k] = clean_v

    # If continuing multi-turn chat and answering previous question in zero-key/local mode (or short direct reply), capture clean value
    pending_before = _build_clarifying_questions(
        dept=dept,
        merged_facts=prior_facts,
        resolved_lang=resolved_lang,
        include_core=True,
        limit=8,
    )
    if raw_text and hist and not force_draft:
        last_asked = _detect_last_asked_field(hist, pending_before)
        should_slot_fill = (llm_turn is None) or (
            last_asked in {"age", "complainant_name", "location"} and len(raw_text.split()) <= 6
        )
        if (
            should_slot_fill
            and last_asked
            and not turn_extracted.get(last_asked)
            and not prior_facts.get(last_asked)
        ):
            cleaned_slot = _strip_field_filler_local(last_asked, raw_text)
            if cleaned_slot and not (last_asked == "location" and _is_vague_location(cleaned_slot)):
                turn_extracted[last_asked] = cleaned_slot

    if turn_extracted.get("location") and _is_vague_location(turn_extracted["location"]):
        turn_extracted.pop("location", None)

    merged_facts: dict[str, str] = dict(prior_facts)
    newly_extracted: list[dict[str, str]] = []
    for k, val in turn_extracted.items():
        clean_v = str(val).strip()
        if not clean_v:
            continue
        if merged_facts.get(k) != clean_v:
            merged_facts[k] = clean_v
            newly_extracted.append(
                {
                    "key": k,
                    "label": FIELD_LABELS.get(k, k.replace("_", " ").title()),
                    "value": clean_v,
                }
            )

    phase2 = evaluate_phase2_pipeline(
        text=narrative_for_match,
        known_facts=merged_facts,
        llm_payload=llm_turn,
        selected_department_id=selected_department_id,
        selected_category_id=selected_category_id,
        selected_authority_id=selected_authority_id,
        has_concrete_topic=has_topic,
    )
    if selected_category_id:
        dept = legacy_dept_for_category(phase2["classification"]["category_id"])
        confidence = phase2["classification"]["classification_confidence"]
        needs_disambiguation = bool(phase2["classification"]["needs_clarification"]) and not force_draft
        no_topic_yet = False

    remaining_questions = _build_clarifying_questions(
        dept=dept,
        merged_facts=merged_facts,
        resolved_lang=resolved_lang,
        include_core=True,
        limit=3,
    )
    next_q = remaining_questions[0] if remaining_questions else None

    if llm_turn and isinstance(llm_turn.get("ready_to_draft"), bool):
        ready_to_draft = bool(force_draft or (llm_turn["ready_to_draft"] and not needs_disambiguation and not no_topic_yet))
    else:
        ready_to_draft = bool(force_draft or (not needs_disambiguation and not no_topic_yet and len(remaining_questions) == 0))

    # Build empathetic reply (prefer LLM bilingual response when valid; else structured empathetic local fallback)
    if (
        llm_turn
        and (llm_turn.get("reply_local") or llm_turn.get("reply_en"))
        and not force_draft
        and not reconciled_override
        and not forced_disambig
    ):
        reply_local = str(llm_turn.get("reply_local") or llm_turn.get("reply_en")).strip()
        reply_en = str(llm_turn.get("reply_en") or reply_local).strip()
    else:
        reply_local, reply_en = _build_empathetic_turn_reply(
            lang_code=resolved_lang,
            dept=None if (needs_disambiguation or no_topic_yet) else dept,
            newly_extracted=newly_extracted,
            next_q=next_q,
            is_disambig=needs_disambiguation,
            ready_to_draft=ready_to_draft,
        )

    user_transcript_local = str((llm_turn or {}).get("user_transcript_local") or raw_text).strip()
    user_transcript_en = str((llm_turn or {}).get("user_transcript_en") or user_transcript_local).strip()
    analysis_engine = (
        str((llm_turn or {}).get("_engine") or stt_engine or "local-verified-kb")
        if (llm_turn or stt_engine)
        else "local-verified-kb"
    )
    if wispr_flow_mode and analysis_engine == "local-verified-kb":
        analysis_engine = "wispr_flow_dictation"

    dept_out: dict[str, Any] | None = None
    if not ((needs_disambiguation or no_topic_yet) and not selected_department_id and not selected_category_id):
        is_custom_routed = bool(
            dept.get("id") == GENERAL_LEGAL_DEPT["id"]
            and isinstance((llm_turn or {}).get("custom_routing"), dict)
            and phase2["classification"].get("category_id") == "cat_general_legal"
        )
        dept_out = sync_legacy_department_with_phase2(
            base_dept=dept,
            classification=phase2["classification"],
            authority_resolution=phase2["authority_resolution"],
            is_custom_routed=is_custom_routed,
        )

    response: dict[str, Any] = {
        "needs_retry": False,
        "taxonomy_version": TAXONOMY_VERSION,
        "detected_language": resolved_lang,
        "detected_language_label": get_language_label(resolved_lang),
        "language": resolved_lang,
        "user_transcript_local": user_transcript_local,
        "user_transcript_en": user_transcript_en,
        "reply_local": reply_local,
        "reply_en": reply_en,
        "newly_extracted": newly_extracted,
        "known_facts": merged_facts,
        "classification": phase2["classification"],
        "jurisdiction": phase2["jurisdiction"],
        "authority_resolution": phase2["authority_resolution"],
        "department": dept_out,
        "confidence": confidence,
        "low_confidence_warning": confidence < 0.62,
        "needs_disambiguation": needs_disambiguation,
        "disambiguate_prompt": LANGUAGE_PROMPTS.get(resolved_lang, LANGUAGE_PROMPTS["en-IN"])["disambiguate_voice"],
        "disambiguate_prompt_en": LANGUAGE_PROMPTS["en-IN"]["disambiguate_voice"],
        "candidate_departments": candidates,
        "ready_to_draft": ready_to_draft,
        "analysis_engine": analysis_engine,
        "stt_engine": stt_engine,
        "clarifying_questions": remaining_questions,
    }

    if ready_to_draft:
        draft_payload = _build_draft_payload(
            dept=dept,
            merged_facts=merged_facts,
            raw_narrative=combined_narrative or raw_text or "Citizen grievance reported via voice session.",
            resolved_lang=resolved_lang,
            llm_payload=llm_turn,
            explicit_values=merged_facts,
            phase2=phase2,
        )
        response["department"] = draft_payload["department"]
        response["spoken_summary"] = draft_payload["spoken_summary"]
        response["spoken_summary_en"] = draft_payload["spoken_summary_en"]
        response["verified_statutes"] = draft_payload["statutes"]
        response["formal_complaint"] = draft_payload["formal_complaint"]
        response["portal_kit"] = draft_payload["portal_kit"]
        response["portal_autofill"] = draft_payload["portal_autofill"]
        response["extracted_facts"] = {
            "complainant_name": merged_facts.get("complainant_name"),
            "age": merged_facts.get("age"),
            "location": merged_facts.get("location"),
            "duration": merged_facts.get("duration"),
            "amount": merged_facts.get("amount"),
            "incident_date": merged_facts.get("incident_date"),
            "raw_narrative": combined_narrative or raw_text,
            "fields": merged_facts,
        }

    return response


def _encode_multipart(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    content_type: str,
    file_bytes: bytes,
) -> tuple[bytes, str]:
    boundary = f"----NyayaDootBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for key, val in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
            f"{val}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _sarvam_lang_code(target_lang: str) -> str:
    """Map NyayaDoot BCP-47 codes to Sarvam-supported BCP-47 codes."""
    norm = _normalize_lang(target_lang) or "hi-IN"
    sarvam_map = {
        "bho-IN": "hi-IN",
        "or-IN": "od-IN",
        "as-IN": "bn-IN",
        "ur-IN": "hi-IN",
    }
    return sarvam_map.get(norm, norm)


_STT_SILENCE_RE = re.compile(
    r"^[\[\(]\s*(?:silence|no\s+speech|inaudible|background\s+noise|noise|music|blank_audio)\s*[\]\)]$",
    re.IGNORECASE,
)


def _sanitize_stt_transcript(raw_txt: str) -> str:
    """Clean civic terms and reject non-speech markers or punctuation-only ASR noise."""
    cleaned = _clean_civic_transcript(raw_txt)
    if not cleaned or _STT_SILENCE_RE.fullmatch(cleaned):
        return ""
    if not re.search(r"[\w\u0900-\u0DFF]", cleaned):
        return ""
    return cleaned


def _normalize_audio_meta(filename: str, content_type: str) -> tuple[str, str]:
    """Strip codec parameters from MIME types and ensure filename extension matches container."""
    clean_mime = (content_type or "audio/webm").split(";")[0].strip().lower() or "audio/webm"
    ext_by_mime = {
        "audio/webm": ".webm",
        "video/webm": ".webm",
        "audio/mp4": ".mp4",
        "audio/m4a": ".m4a",
        "audio/x-m4a": ".m4a",
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/wave": ".wav",
        "audio/ogg": ".ogg",
        "audio/opus": ".ogg",
        "audio/mpeg": ".mp3",
        "audio/mp3": ".mp3",
        "audio/flac": ".flac",
    }
    raw_name = (filename or "recording.webm").strip() or "recording.webm"
    if "." in raw_name:
        ext = "." + raw_name.rsplit(".", 1)[1].lower()
        if ext in set(ext_by_mime.values()):
            return raw_name, clean_mime
        base_name = raw_name.rsplit(".", 1)[0] or "recording"
    else:
        base_name = raw_name
    return f"{base_name}{ext_by_mime.get(clean_mime, '.webm')}", clean_mime


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "recording.webm",
    content_type: str = "audio/webm",
    language: str = "hi-IN",
) -> dict[str, Any]:
    """Transcribe recorded audio using Sarvam, Groq, OpenAI Whisper, or Gemini if configured."""
    if not audio_bytes or len(audio_bytes) < 400:
        return {
            "ok": False,
            "transcript": "",
            "detected_language": None,
            "engine": "none",
            "message": "Recorded audio was too short or empty. Please speak clearly or type your message.",
        }

    sarvam_key = _clean_api_key("SARVAM_API_KEY")
    groq_key = _clean_api_key("GROQ_API_KEY")
    openai_key = _clean_api_key("OPENAI_API_KEY")
    gemini_key = _clean_api_key("GEMINI_API_KEY")
    is_auto = language == "auto"
    safe_filename, clean_mime = _normalize_audio_meta(filename, content_type)

    had_provider_error = False
    has_any_stt_key = bool(sarvam_key or groq_key or openai_key or gemini_key)

    if sarvam_key:
        primary_stt_model = os.getenv("SARVAM_STT_MODEL", "").strip() or "saaras:v4"
        stt_mode = os.getenv("SARVAM_STT_MODE", "").strip() or "codemix"
        candidate_models = [primary_stt_model]
        if primary_stt_model == "saaras:v4":
            candidate_models.append("saaras:v3")
        for idx, stt_model in enumerate(candidate_models):
            try:
                fields: dict[str, str] = {"model": stt_model}
                if stt_model.startswith("saaras"):
                    fields["mode"] = stt_mode
                if stt_model == "saaras:v4":
                    fields["keyterms"] = json.dumps(
                        [
                            "Ward",
                            "Ward No",
                            "Ward Number",
                            "Electricity",
                            "Power cut",
                            "Power shortage",
                            "Transformer",
                            "Voltage",
                            "Meter",
                            "Street light",
                            "Water supply",
                            "Pipeline",
                            "Colony",
                            "Nagar",
                            "District",
                            "Panchayat",
                            "Complaint",
                            "Lodge",
                            "Pension",
                            "Aadhaar",
                            "Ration Card",
                            "MGNREGA",
                            "UTR",
                            "FIR",
                            "Ayushman",
                            "PM-JAY",
                            "e-District",
                            "Consumer",
                            "RTI",
                        ]
                    )
                fields["language_code"] = "unknown" if is_auto else _sarvam_lang_code(language)
                body, ctype = _encode_multipart(
                    fields,
                    "file",
                    safe_filename,
                    clean_mime,
                    audio_bytes,
                )
                req = urllib.request.Request(
                    "https://api.sarvam.ai/speech-to-text",
                    data=body,
                    headers={"Content-Type": ctype, "api-subscription-key": sarvam_key},
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    txt = _sanitize_stt_transcript(data.get("transcript") or "")
                    det = _normalize_lang(data.get("language_code"))
                    if txt:
                        inferred_txt = _infer_text_language(txt)
                        resolved_det = (
                            "bho-IN"
                            if (det == "hi-IN" and inferred_txt == "bho-IN")
                            else (det or inferred_txt)
                        )
                        return {
                            "ok": True,
                            "transcript": txt,
                            "detected_language": resolved_det,
                            "language_probability": data.get("language_probability"),
                            "engine": "sarvam",
                        }
                break
            except urllib.error.HTTPError as exc:
                had_provider_error = True
                _log_provider_error(f"stt:sarvam:{stt_model}", exc)
                if idx + 1 < len(candidate_models):
                    continue
            except _HTTP_CALL_EXCEPTIONS as exc:
                had_provider_error = True
                _log_provider_error(f"stt:sarvam:{stt_model}", exc)
                break

    if groq_key:
        try:
            fields = {
                "model": "whisper-large-v3-turbo",
                "response_format": "verbose_json",
                "prompt": GOVERNANCE_STT_HINTS,
            }
            if not is_auto:
                iso_lang = language.split("-")[0].lower()
                whisper_lang = "hi" if iso_lang == "bho" else iso_lang
                if whisper_lang in _WHISPER_SUPPORTED_LANGS:
                    fields["language"] = whisper_lang
            body, ctype = _encode_multipart(
                fields,
                "file",
                safe_filename,
                clean_mime,
                audio_bytes,
            )
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                data=body,
                headers={
                    "Content-Type": ctype,
                    "Authorization": f"Bearer {groq_key}",
                    "User-Agent": "NyayaDoot/0.4",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = _sanitize_stt_transcript(data.get("text") or "")
                det = _normalize_lang(data.get("language"))
                if txt:
                    return {
                        "ok": True,
                        "transcript": txt,
                        "detected_language": det or _infer_text_language(txt),
                        "engine": "groq-whisper",
                    }
        except _HTTP_CALL_EXCEPTIONS as exc:
            had_provider_error = True
            _log_provider_error("stt:groq", exc)

    if openai_key:
        try:
            fields = {
                "model": "whisper-1",
                "response_format": "verbose_json",
                "prompt": GOVERNANCE_STT_HINTS,
            }
            if not is_auto:
                iso_lang = language.split("-")[0].lower()
                whisper_lang = "hi" if iso_lang == "bho" else iso_lang
                if whisper_lang in _WHISPER_SUPPORTED_LANGS:
                    fields["language"] = whisper_lang
            body, ctype = _encode_multipart(
                fields,
                "file",
                safe_filename,
                clean_mime,
                audio_bytes,
            )
            req = urllib.request.Request(
                "https://api.openai.com/v1/audio/transcriptions",
                data=body,
                headers={"Content-Type": ctype, "Authorization": f"Bearer {openai_key}"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = _sanitize_stt_transcript(data.get("text") or "")
                det = _normalize_lang(data.get("language"))
                if txt:
                    return {
                        "ok": True,
                        "transcript": txt,
                        "detected_language": det or _infer_text_language(txt),
                        "engine": "openai-whisper",
                    }
        except _HTTP_CALL_EXCEPTIONS as exc:
            had_provider_error = True
            _log_provider_error("stt:openai", exc)

    if gemini_key:
        try:
            b64_audio = base64.b64encode(audio_bytes).decode("ascii")
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash:generateContent?key={gemini_key}"
            )
            lang_hint = (
                f"auto-detect any Indian language ({', '.join(SUPPORTED_LANGUAGE_CODES)})"
                if is_auto
                else language
            )
            payload = {
                "contents": [
                    {
                        "parts": [
                            {
                                "text": (
                                    f"Transcribe this citizen voice complaint verbatim (expected language: {lang_hint}). "
                                    f"Pay careful attention to {GOVERNANCE_STT_HINTS} "
                                    "Return ONLY JSON with keys: transcript (string) and detected_language "
                                    f"(one of {', '.join(SUPPORTED_LANGUAGE_CODES)})."
                                )
                            },
                            {"inlineData": {"mimeType": clean_mime, "data": b64_audio}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw = (data["candidates"][0]["content"]["parts"][0].get("text") or "").strip()
                parsed = _extract_json_object(raw)
                txt = _sanitize_stt_transcript(parsed.get("transcript") or "")
                det = _normalize_lang(parsed.get("detected_language"))
                if txt:
                    return {
                        "ok": True,
                        "transcript": txt,
                        "detected_language": det or _infer_text_language(txt),
                        "engine": "gemini-stt",
                    }
        except _HTTP_CALL_EXCEPTIONS as exc:
            had_provider_error = True
            _log_provider_error("stt:gemini", exc)

    if had_provider_error:
        return {
            "ok": False,
            "transcript": "",
            "detected_language": None,
            "engine": "stt-fallback-error",
            "message": "Server transcription could not reach cloud STT right now. Please type below or tap a Quick Demo Preset.",
        }

    if has_any_stt_key:
        return {
            "ok": False,
            "transcript": "",
            "detected_language": None,
            "engine": "stt-empty-audio",
            "message": "Could not catch speech clearly. Please speak closer to the mic or type below.",
        }

    return {
        "ok": False,
        "transcript": "",
        "detected_language": None,
        "engine": "local-fallback",
        "message": (
            "Audio captured, but browser speech recognition returned empty and no cloud STT key is configured. "
            "Please type your complaint or tap a Quick Demo Preset below."
        ),
    }


def synthesize_speech_bytes(text: str, language: str = "hi-IN") -> tuple[bytes, str] | None:
    """Optionally synthesize vernacular TTS via Sarvam Bulbul or OpenAI TTS; return None if unavailable."""
    cleaned = text.strip()
    if not cleaned:
        return None
    target_lang = _normalize_lang(language) or "hi-IN"
    sarvam_key = _clean_api_key("SARVAM_API_KEY")
    openai_key = _clean_api_key("OPENAI_API_KEY")

    try:
        if sarvam_key:
            sarvam_lang = _sarvam_lang_code(target_lang)
            primary_tts_model = os.getenv("SARVAM_TTS_MODEL", "").strip() or "bulbul:v4-flash"
            custom_speaker = os.getenv("SARVAM_TTS_SPEAKER", "").strip()
            tts_attempts: list[tuple[str, str]] = [
                (
                    primary_tts_model,
                    custom_speaker
                    or ("shubh_enhi_ads" if "v4" in primary_tts_model else "shubh"),
                )
            ]
            if primary_tts_model != "bulbul:v3":
                tts_attempts.append(("bulbul:v3", "shubh"))

            for idx, (tts_model, speaker_name) in enumerate(tts_attempts):
                try:
                    payload = {
                        "inputs": [cleaned[:2500]],
                        "target_language_code": sarvam_lang,
                        "speaker": speaker_name,
                        "model": tts_model,
                    }
                    req = urllib.request.Request(
                        "https://api.sarvam.ai/text-to-speech",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "api-subscription-key": sarvam_key,
                        },
                    )
                    with urllib.request.urlopen(req, timeout=12) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        audios = data.get("audios") or []
                        if audios:
                            return base64.b64decode(audios[0]), "audio/wav"
                    break
                except urllib.error.HTTPError as exc:
                    _log_provider_error(f"tts:sarvam:{tts_model}", exc)
                    if idx + 1 < len(tts_attempts):
                        continue
                    break

        if openai_key:
            payload = {
                "model": "gpt-4o-mini-tts",
                "voice": "alloy",
                "input": cleaned[:1000],
            }
            req = urllib.request.Request(
                "https://api.openai.com/v1/audio/speech",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {openai_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                return resp.read(), "audio/mpeg"
    except _HTTP_CALL_EXCEPTIONS as exc:
        _log_provider_error("tts", exc)
        return None

    return None
