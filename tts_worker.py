#!/usr/bin/env python3
"""Persistent Kokoro ONNX TTS worker for Wispr Go (stdin/stdout JSON-lines)."""

import base64
import io
import json
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "kokoro-v1.0.int8.onnx")
VOICES_PATH = os.path.join(BASE_DIR, "models", "voices-v1.0.bin")

DEFAULT_HI_VOICE = os.getenv("KOKORO_HINDI_VOICE", "hf_alpha")
DEFAULT_EN_VOICE = os.getenv("KOKORO_EN_VOICE", "bf_emma")
DEFAULT_SPEED = float(os.getenv("KOKORO_SPEED", "0.98"))

# Exact Hinglish / kirana vocabulary -> Devanagari for authentic Hindi prosody
HINGLISH_WORDS = {
    "theek": "ठीक",
    "thik": "ठीक",
    "hai": "है",
    "hain": "हैं",
    "udhaar": "उधार",
    "udhar": "उधार",
    "jama": "जमा",
    "kul": "कुल",
    "baaki": "बाकी",
    "baki": "बाकी",
    "rupaye": "रुपये",
    "rupya": "रुपया",
    "rupees": "रुपये",
    "rupee": "रुपया",
    "hisaab": "हिसाब",
    "hisab": "हिसाब",
    "clear": "क्लियर",
    "kuch": "कुछ",
    "nahi": "नहीं",
    "nahin": "नहीं",
    "is": "इस",
    "iss": "इस",
    "hafte": "हफ्ते",
    "sabse": "सबसे",
    "zyada": "ज़्यादा",
    "jyada": "ज़्यादा",
    "entry": "एंट्री",
    "wapas": "वापस",
    "le": "ले",
    "li": "ली",
    "gayi": "गयी",
    "gaye": "गये",
    "gaya": "गया",
    "maaf": "माफ़",
    "kijiye": "कीजिये",
    "samajh": "समझ",
    "aaya": "आया",
    "phir": "फिर",
    "fir": "फिर",
    "se": "से",
    "boliye": "बोलिये",
    "kitne": "कितने",
    "kitna": "कितना",
    "amount": "अमाउंट",
    "kaunse": "कौनसे",
    "customer": "कस्टमर",
    "ki": "की",
    "ke": "के",
    "ka": "का",
    "ko": "को",
    "ne": "ने",
    "mein": "में",
    "baat": "बात",
    "kar": "कर",
    "rahe": "रहे",
    "raha": "रहा",
    "rahi": "रही",
    "naam": "नाम",
    "naya": "नया",
    "nayi": "नयी",
    "haan": "हाँ",
    "han": "हाँ",
    "khata": "खाता",
    "khol": "खोल",
    "doon": "दूँ",
    "do": "दो",
    "mil": "मिल",
    "wali": "वाली",
    "wala": "वाला",
    "wale": "वाले",
    "ya": "या",
    "aur": "और",
    "sahi": "सही",
    "kiya": "किया",
    "jagah": "जगह",
    "save": "सेव",
    "poora": "पूरा",
    "pura": "पूरा",
    "sab": "सब",
    "kisi": "किसी",
    "namaste": "नमस्ते",
    "ji": "जी",
    "aapka": "आपका",
    "aapke": "आपके",
    "jab": "जब",
    "suvidha": "सुविधा",
    "ho": "हो",
    "de": "दे",
    "dijiye": "दीजिये",
    "dhanyavaad": "धन्यवाद",
    "dhanyawad": "धन्यवाद",
    "payment": "पेमेंट",
    "samaan": "सामान",
    "saman": "सामान",
    "ration": "राशन",
    "chawal": "चावल",
    "tel": "तेल",
    "mandir": "मंदिर",
    "gali": "गली",
    "school": "स्कूल",
    "basti": "बस्ती",
    "side": "साइड",
    "station": "स्टेशन",
    "road": "रोड",
    "kachhi": "कच्ची",
    "saamne": "सामने",
    "samne": "सामने",
    "sunitha": "सुनीता",
    "sunita": "सुनीता",
    "ramesh": "रमेश",
    "lakshmi": "लक्ष्मी",
    "laxmi": "लक्ष्मी",
    "suresh": "सुरेश",
    "meena": "मीना",
    "prakash": "प्रकाश",
    "deepak": "दीपक",
    "aunty": "आंटी",
    "uncle": "अंकल",
    "bhaiya": "भैया",
    "bhai": "भाई",
    "amma": "अम्मा",
    "anna": "अन्ना",
    "kaka": "काका",
    "didi": "दीदी",
    "chacha": "चाचा",
    "tai": "ताई",
    "akka": "अक्का",
    "behen": "बहन",
    "sir": "सर",
    "madam": "मैडम",
    "say": "से",
    "to": "टू",
    "generate": "जनरेट",
    "a": "अ",
    "reminder": "रिमाइंडर",
    "please": "प्लीज़",
    "pick": "पिक",
    "first": "फर्स्ट",
    "yaad": "याद",
    "dila": "दिला",
    "karo": "करो",
    "liya": "लिया",
    "liye": "लिये",
    "diya": "दिया",
    "diye": "दिये",
    "dedh": "डेढ़",
    "sau": "सौ",
    "hazaar": "हज़ार",
    "hazar": "हज़ार",
    "lakh": "लाख",
    "paanch": "पाँच",
    "panch": "पाँच",
    "chaar": "चार",
    "char": "चार",
    "teen": "तीन",
    "chalis": "चालीस",
    "nabbe": "नब्बे",
    "ok": "ओके",
    "cancel": "कैंसल",
    "rahul": "राहुल",
    "rajesh": "राजेश",
    "sunil": "सुनील",
    "patel": "पटेल",
    "verma": "वर्मा",
    "sharma": "शर्मा",
    "gupta": "गुप्ता",
    "kumar": "कुमार",
    "singh": "सिंह",
    "devi": "देवी",
}

VOWELS_INDEP = {
    "aa": "आ", "ai": "ऐ", "au": "औ", "ee": "ई", "oo": "ऊ",
    "a": "अ", "e": "ए", "i": "इ", "o": "ओ", "u": "उ",
}

MATRAS = {
    "aa": "ा", "ai": "ै", "au": "ौ", "ee": "ी", "oo": "ू",
    "a": "", "e": "े", "i": "ि", "o": "ो", "u": "ु",
}

CONSONANTS = {
    "chh": "छ", "ksh": "क्ष", "sh": "श", "ch": "च", "th": "थ",
    "dh": "ध", "bh": "भ", "ph": "फ", "kh": "ख", "gh": "घ",
    "jh": "झ", "ng": "ंग", "ny": "न्य",
    "k": "क", "g": "ग", "c": "क", "j": "ज", "t": "त", "d": "द",
    "n": "न", "p": "प", "f": "फ़", "b": "ब", "m": "म",
    "y": "य", "r": "र", "l": "ल", "v": "व", "w": "व",
    "s": "स", "h": "ह", "z": "ज़", "q": "क", "x": "क्स",
}

VOWEL_KEYS = sorted(VOWELS_INDEP.keys(), key=len, reverse=True)
CONS_KEYS = sorted(CONSONANTS.keys(), key=len, reverse=True)


def roman_word_to_devanagari(word: str) -> str:
    """Best-effort phonetic Roman-to-Devanagari transliterator for unknown names."""
    w = word.lower()
    if w in HINGLISH_WORDS:
        return HINGLISH_WORDS[w]
    out = []
    i = 0
    n = len(w)
    while i < n:
        matched_c = None
        for ck in CONS_KEYS:
            if w.startswith(ck, i):
                matched_c = ck
                break
        if matched_c:
            dev_c = CONSONANTS[matched_c]
            i += len(matched_c)
            # Check for trailing vowel
            matched_v = None
            for vk in VOWEL_KEYS:
                if w.startswith(vk, i):
                    matched_v = vk
                    break
            if matched_v:
                # Word-final single 'a' in Romanized Indian words/names is usually 'ा' (Priya, Pooja, Neha)
                if matched_v == "a" and i + 1 == n and len(out) > 0:
                    out.append(dev_c + "ा")
                else:
                    out.append(dev_c + MATRAS[matched_v])
                i += len(matched_v)
            else:
                # Word-final consonant drops inherent schwa cleanly without halant;
                # medial consonant cluster uses halant only if another consonant follows.
                if i < n and any(w.startswith(ck, i) for ck in CONS_KEYS):
                    if matched_c == "n":
                        out.append("ं")
                    else:
                        out.append(dev_c + "्")
                else:
                    out.append(dev_c)
            continue

        matched_v = None
        for vk in VOWEL_KEYS:
            if w.startswith(vk, i):
                matched_v = vk
                break
        if matched_v:
            out.append(VOWELS_INDEP[matched_v])
            i += len(matched_v)
            continue

        out.append(w[i])
        i += 1
    return "".join(out)


def hinglish_to_devanagari(text: str) -> str:
    """Convert Romanized Hinglish tokens to Devanagari while keeping numbers & punctuation."""
    parts = re.split(r"([A-Za-z]+)", text)
    converted = []
    for part in parts:
        if part and part.isalpha() and part.isascii():
            converted.append(roman_word_to_devanagari(part))
        else:
            converted.append(part)
    return "".join(converted)


def prepare_text(text: str, lang: str) -> tuple[str, str, str]:
    """Return (prepared_text, kokoro_lang, voice_id)."""
    clean = re.sub(r"\s*[—–·|]\s*", ", ", text.replace("₹", "").replace("।", "."))
    clean = re.sub(r"\s+", " ", clean).strip()

    is_indic_lang = bool(re.match(r"^(hi|mr|ta|kn|te)\b", lang or "", re.I))
    if not is_indic_lang:
        return clean, "en-gb", DEFAULT_EN_VOICE

    # If text contains Tamil/Kannada/Telugu script directly, Kokoro doesn't support it
    if re.search(r"[\u0B80-\u0D7F]", clean):
        raise ValueError("unsupported_script")

    return hinglish_to_devanagari(clean), "hi", DEFAULT_HI_VOICE


def main() -> None:
    kokoro = Kokoro(MODEL_PATH, VOICES_PATH)
    # Warm up phonemizer/session slightly
    sys.stdout.write(json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            text = str(req.get("text", "")).strip()
            lang = str(req.get("lang", "hi-IN"))
            speed = float(req.get("speed") or DEFAULT_SPEED)
            speed = max(0.7, min(1.3, speed))

            if not text:
                raise ValueError("empty_text")

            prepared, k_lang, voice = prepare_text(text, lang)
            if req.get("voice") and req["voice"] in kokoro.voices:
                voice = req["voice"]

            samples, sr = kokoro.create(prepared, voice=voice, speed=speed, lang=k_lang)
            # Subtle fade-out tail prevents click on audio playback
            if len(samples) > 240:
                fade = np.linspace(1.0, 0.0, 120, dtype=samples.dtype)
                samples[-120:] *= fade

            buf = io.BytesIO()
            sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
            wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            sys.stdout.write(
                json.dumps(
                    {
                        "id": req_id,
                        "ok": True,
                        "wav_b64": wav_b64,
                        "voice": voice,
                        "lang": k_lang,
                        "prepared": prepared,
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(
                json.dumps({"id": req_id, "ok": False, "error": str(exc)}) + "\n"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
