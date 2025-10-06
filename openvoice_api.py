
import asyncio
import base64
import json
import logging
import os
import tempfile
import torch
import soundfile as sf
from fastapi import FastAPI, WebSocket
from OpenVoice.openvoice.api import BaseSpeakerTTS, ToneColorConverter
from OpenVoice.openvoice import se_extractor
import librosa
import numpy as np

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [%(levelname)s] %(message)s')

app = FastAPI()

device = "cuda" if torch.cuda.is_available() else "cpu"
logging.info(f"[Init] Using device: {device}")

tts = BaseSpeakerTTS(config_path="OpenVoice/checkpoints/base_speakers/EN/config.json")
tts.load_ckpt("OpenVoice/checkpoints/base_speakers/EN/checkpoint.pth")
tts.device = device

converter = ToneColorConverter(config_path="OpenVoice/checkpoints/converter/config.json")
converter.load_ckpt("OpenVoice/checkpoints/converter/checkpoint.pth")
converter.device = device

src_se = torch.load("OpenVoice/checkpoints/base_speakers/EN/en_default_se.pth",
                    map_location=device).to(device)

EMOTION_REFS = {
    "neutral": "assets/voice_preview_indian-girl.wav",
    "happy": "assets/voice_preview_indian-girl-happy.wav",
    "sad": "assets/voice_preview_indian-girl-sad.wav",
    "excited": "assets/voice_preview_indian-girl-excited.wav",
    "curious": "assets/voice_preview_curious_furious.wav",
    "furious": "assets/voice_preview_curious_furious.wav",
    "fear": "assets/voice_preview_fear.wav",
    "anger": "assets/voice_preview_anger.wav"
}

CHUNK_SIZE = 4096
_tgt_se_cache = {}

def make_eol_token(sr=48000):
    return np.zeros(CHUNK_SIZE, dtype=np.float32)

# -- replace current generate_tts_chunks with this implementation --
async def generate_tts_chunks(text: str, tone: str = "neutral"):
    if tone not in EMOTION_REFS:
        tone = "neutral"
    ref_path = EMOTION_REFS[tone]

    # load/extract target SE once per tone (threaded)
    if tone in _tgt_se_cache:
        tgt_se = _tgt_se_cache[tone]
    else:
        audio_filename = os.path.basename(ref_path)
        tgt_se, _ = await asyncio.to_thread(se_extractor.get_se, ref_path, converter, audio_filename)
        _tgt_se_cache[tone] = tgt_se

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_base, \
         tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_out:
        base_audio_path, output_audio_path = tmp_base.name, tmp_out.name

    wav_tmp_path = None
    try:
        await asyncio.to_thread(tts.tts, text, base_audio_path, "default", "English", 1.0)
        await asyncio.to_thread(converter.convert, base_audio_path, src_se, tgt_se, output_audio_path, 0.3, "@MyShell")

        audio_data, sample_rate = sf.read(output_audio_path, dtype='float32')
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        #if sample_rate != 48000:
        audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=48000)
        sample_rate = 48000

        # write a proper WAV file with header (PCM_16) and return its bytes
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav_tmp:
            wav_tmp_path = wav_tmp.name
            sf.write(wav_tmp_path, audio_data, sample_rate)

        with open(wav_tmp_path, "rb") as f:
            wav_bytes = f.read()

        return wav_tmp_path, sample_rate

    finally:
        for p in (base_audio_path, output_audio_path):
            if p and os.path.exists(p):
                try: os.remove(p)
                except: pass

# -- update tts_stream_ws to await and stream the returned WAV in chunks --
@app.websocket("/audio")
async def tts_stream_ws(websocket: WebSocket):
    await websocket.accept()
    try:
        async for message in websocket.iter_text():
            data = json.loads(message)
            text = data.get("text")
            tone = data.get("tone", "neutral")
            if not text:
                await websocket.send_json({"error": "Missing 'text'"})
                continue

            wav_bytes, sample_rate = await generate_tts_chunks(text, tone=tone)

            # stream WAV bytes in CHUNK_SIZE slices (base64)
            start = 0
            total = len(wav_bytes)
            while start < total:
                end = min(start + CHUNK_SIZE, total)
                chunk = wav_bytes[start:end]
                await websocket.send_json({
                    "pcm_base64": base64.b64encode(chunk).decode("ascii"),
                    "sample_rate": sample_rate
                })
                start = end

            await websocket.send_json({"status": "done"})

    except Exception as e:
        logging.exception(f"[WS Audio ERROR] {e}")
    finally:
        await websocket.close()
        logging.info(f"[WS Audio] Client disconnected")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9001)
