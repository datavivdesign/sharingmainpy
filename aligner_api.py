
import os, json, base64, asyncio, logging, shutil
from tempfile import NamedTemporaryFile
from nltk import download
from nltk.data import find
from forcealign import ForceAlign
import concurrent.futures
from fastapi import FastAPI, WebSocket
import re
import io
import soundfile as sf
import numpy as np

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [%(levelname)s] %(message)s')

app = FastAPI()

def patch_pyfoal_nltk_bug():
    try:
        download('averaged_perceptron_tagger')
        nltk_path = str(find('taggers/averaged_perceptron_tagger'))
        eng_path = nltk_path.replace('averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')
        if not os.path.exists(eng_path):
            shutil.copytree(nltk_path, eng_path)
        os.environ["PYFOAL_TAGGER_PATH"] = eng_path
        logging.info("✅ Patched NLTK tagger path for PyFoal.")
    except Exception as e:
        logging.exception("❌ Failed to patch nltk model for pyfoal:")

patch_pyfoal_nltk_bug()

PHONEME_DICT_PATH = "phoneme_to_viseme.json"
with open(PHONEME_DICT_PATH, "r") as f:
    PHONEME_TO_VISEME = json.load(f)

def split_diphthong(phoneme, start, end):
    """Split diphthongs with 70/30 timing."""
    visemes = PHONEME_TO_VISEME[phoneme]
    if isinstance(visemes, list) and len(visemes) == 2:
        v1, v2 = visemes
        mid = start + (end - start) * 0.7
        return [
            {"name": v1, "intensity": 1, "start": start, "end": mid},    
            {"name": v2, "intensity": 1, "start": mid, "end": end}
        ]
    else:
        return [{"name": visemes, "intensity": 1, "start": start, "end": end}]

def map_phonemes_to_visemes(phonemes):
    """
    Accepts phonemes in the form:
      {"text": "...", "duration": total_duration, "word-phonemes": [ { "word": "...", "start": ..., "end": ..., "phonemes": [ { "phoneme": "AH0", "start": ..., "end": ...}, ... ] }, ... ] }
    Returns an ordered list of viseme events with absolute start/end times.
    """
    total_duration = phonemes.get("duration", 0.0)
    visemes = []
    prev_end = 0.0
    count_phonemes = 0

    for word in phonemes.get("word-phonemes", []):
        for p in word.get("phonemes", []):
            count_phonemes += 1
            base = ''.join([c for c in p["phoneme"] if not c.isdigit()]).upper()
            start, end = float(p["start"]), float(p["end"])

            # fill silence gap between last phoneme and this one (small threshold)
            if start > prev_end + 0.01:
                visemes.append({"name": "sil", "intensity": 1.0, "start": prev_end, "end": start})

            if base in PHONEME_TO_VISEME:
                visemes.extend(split_diphthong(base, start, end))
            else:
                visemes.append({"name": "sil", "intensity": 1.0, "start": start, "end": end})

            prev_end = end

    if prev_end < total_duration:
        visemes.append({"name": "sil", "intensity": 1.0, "start": prev_end, "end": total_duration})

    logging.info(f"Mapped {count_phonemes} phonemes to {len(visemes)} viseme events. Example: {visemes[:5]}{'...' if len(visemes)>5 else ''}")
    return visemes

MIN_VISEME_DURATION = 0.5

executor = concurrent.futures.ThreadPoolExecutor()

async def align_async(audio_bytes, text):
    """
    Accept bytes or dict; call the async generator align_audio_with_transcript and return
    the first phoneme result (for simple single-audio alignment).
    """
    if isinstance(audio_bytes, (bytes, bytearray)):
        audio_dict = {"chunks": [audio_bytes], "sample_rate": 48000}
    else:
        audio_dict = audio_bytes

    async for phonemes, audio in align_audio_with_transcript(audio_dict, [text]):
        return phonemes
    return None

def phoneme_weight(phoneme):
    # stressed vowel
    if re.match(r".*[1-2]$", phoneme):
        return 3.0
    # unstressed vowel
    if re.match(r".*0$", phoneme):
        return 2.0
    #  nasals / liquids / glides
    if phoneme in ["M", "N", "NG", "L", "R", "W", "Y"]:
        return 1.5
    # fricatives
    if phoneme in ["F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH"]:
        return 1.2
    # stops/affricates
    if phoneme in ["P", "B", "T", "D", "K", "G", "CH", "JH"]:
        return 1.0
    # fallback
    return 1.0

async def align_audio_with_transcript(audio_bytes: dict, transcripts: list):
    #sample_rate = audio_bytes.get("sample_rate", 48000)
    for audio_file, transcript in zip(audio_bytes["chunks"], transcripts):
        audio, sr = sf.read(audio_file, always_2d=True)
        audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        #try:
            # try reading as wav-like bytes (handles header'd WAV)
        #    audio, sr = sf.read(audio_file, always_2d=True)
            #if arr.ndim > 1:
            #    arr = arr.mean(axis=1)
        #    sr = sr_detected
        #except Exception:
            # fallback: raw int16 PCM assumed
        #    sr = audio_bytes.get("sample_rate", sample_rate)  # sample_rate variable defined earlier in function
        #    arr = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32767.0

        # write a proper WAV to tmp_path
        #sf.write(tmp_path, arr, int(sr), format='WAV', subtype='PCM_16')
        total_duration = audio.shape[0] / float(sr)
        logging.info(f"Audio file: {audio_file} opened with duration {total_duration:.3f}s for transcript: '{transcript}...'")

        try:
            aligner = ForceAlign(audio_file=audio_file, transcript=transcript)
            words = aligner.inference()
            logging.info(f"ForceAlign processed {len(words)} words from transcript.")
            phonemes = {"text": transcript, "duration": total_duration, "word-phonemes": []}
            for w in words:
                if not w.phonemes:
                    continue
                
                w_p = {"word": w.word, "start": float(w.time_start), "end": float(w.time_end), "phonemes": []}
                if hasattr(w.phonemes[0], 'phoneme'):
                    for p in w.phonemes:
                        w_p["phonemes"].append({"phoneme": p.phoneme, "start": float(p.time_start), "end": float(p.time_end)})
                else:
                    dur = w.time_end - w.time_start
                    weights = [phoneme_weight(p) for p in w.phonemes]
                    total_weight = sum(weights)
                    current = w.time_start
                    for p, wgt in zip(w.phonemes, weights):
                        p_dur = dur * (wgt / total_weight)
                        w_p["phonemes"].append({"phoneme": p, "start": float(current), "end": float(current + p_dur)})
                        current += p_dur
                phonemes["word-phonemes"].append(w_p)
            logging.info(f"Extracted {len(phonemes['word-phonemes'])} phonemes from audio alignment.")
            yield phonemes, audio_int16
        finally:
            os.remove(audio_file)
            logging.info(f"Temporary audio file {audio_file} removed.")

@app.websocket("/stream")
async def viseme_stream(websocket: WebSocket):
    await websocket.accept()
    logging.info("WebSocket connection accepted.")

    try:
        async for message in websocket.iter_text():
            data = json.loads(message)
            text = data.get("text")
            audio_b64 = data.get("audio_base64")

            if not text or not audio_b64:
                await websocket.send_json({"error": "Missing 'text' or 'audio_base64'"})
                logging.warning("Received message missing 'text' or 'audio_base64'")
                continue

            logging.info(f"Received audio of size {len(audio_b64)} bytes and text: '{text[:30]}...'")
            audio_bytes = base64.b64decode(audio_b64)

            phonemes = await align_async(audio_bytes, text)
            visemes = map_phonemes_to_visemes(phonemes)

            await websocket.send_json({"visemes": visemes, "status": "ok"})
            logging.info(f"Sent {len(visemes)} visemes to frontend.")

    except Exception as e:
        logging.exception(f"Error in WebSocket stream: {e}")
        await websocket.send_json({"error": str(e)})
    finally:
        await websocket.close()
        logging.info("WebSocket connection closed.")

if __name__ == "__main__":
    import uvicorn
    logging.info("Starting aligner_api FastAPI server on 0.0.0.0:8765")
    uvicorn.run(app, host="localhost", port=8765)
