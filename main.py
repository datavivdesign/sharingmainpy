import asyncio
import base64
import io
import json
import logging
import os
import time
from datetime import datetime

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from langdetect import detect
import numpy as np
import librosa
import soundfile as sf
import re

from utils.audio_processing import (
    capture_and_transcribe_audio,
    check_user_spoke,
    vad_listener_task,
    transcribe_audio_file,
)
from utils.llm_interaction import generate_llm_response
from openvoice_api import generate_tts_chunks
from utils.rag_handler import (
    trigger_rag_pipeline as open_pdf_dialog_and_store,
    retrieve_rag_context,
    rag_collection,
)
from aligner_api import align_audio_with_transcript, map_phonemes_to_visemes
from openvoice_api import tts_stream_ws  

CHUNK_SIZE = 4096
target_sample_rate = 48000
intro_broadcast_done = False
STREAM_DELAY_FACTOR = 1.2 


logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [%(levelname)s] %(message)s')

logger = logging.getLogger(__name__)
logger.info("="*60)
logger.info("FastAPI WebSocket Voice Assistant Starting Up")
logger.info(f"Target sample rate: {target_sample_rate}")
logger.info(f"Chunk size: {CHUNK_SIZE}")
logger.info("="*60)

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
logger.info("FastAPI app initialized with CORS middleware")

mic_clients = set()
logger.info("WebSocket client pool initialized")

user_audio_queue = asyncio.Queue()
frontend_text_queue = asyncio.Queue()
logger.info("Audio and text queues initialized")
stats = {
    "connections_total": 0,
    "connections_active": 0,
    "messages_received": 0,
    "messages_broadcast": 0,
    "audio_chunks_processed": 0,
    "tts_generations": 0,
    "rag_queries": 0,
    "errors": 0
}

def log_stats():
    """Log current statistics"""
    logger.info(f"[STATS] {stats}")

def _drop_dead(ws_set, ws):
    try:
        logger.debug(f"[WS CLEANUP] Removing dead client: {ws.client}")
        ws_set.discard(ws)
        stats["connections_active"] = len(ws_set)
        logger.info(f"[WS CLEANUP] Active connections: {stats['connections_active']}")
    except Exception as e:
        logger.error(f"[WS CLEANUP ERROR] Failed to remove client: {e}")
        pass

import numpy as np

def clean_float32_pcm(arr: np.ndarray) -> np.ndarray:
    """Ensure PCM array is valid, no NaNs/Infs, clipped to [-1.0,1.0]."""
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, -1.0, 1.0)
    return arr

def sanitize_and_resample_wav_chunks(wav_chunks, target_sample_rate=48000):
    """
    Take a list of full WAV chunks (bytes), sanitize each one independently,
    resample if needed, and return a list of clean 16-bit PCM WAV bytes.
    """
    logger = logging.getLogger("uvicorn.error")
    clean_chunks = []

    for idx, wav_bytes in enumerate(wav_chunks):
        process_start = time.time()

        # decode to float32
        arr, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)  # force mono

        # sanitize
        nan_count = np.sum(np.isnan(arr))
        inf_count = np.sum(np.isinf(arr))
        if nan_count > 0 or inf_count > 0:
            logger.warning(f"[Sanitize] Chunk {idx}: {nan_count} NaN, {inf_count} Inf")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = np.clip(arr, -1.0, 1.0)

        # resample
        if sr != target_sample_rate:
            logger.debug(f"[Sanitize] Chunk {idx}: resampling {sr} → {target_sample_rate}")
            arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sample_rate)
            sr = target_sample_rate

        # back to PCM16 WAV
        wav_buffer = io.BytesIO()
        sf.write(wav_buffer, arr, sr, format="WAV", subtype="PCM_16")
        wav_buffer.seek(0)
        clean_wav = wav_buffer.read()

        clean_chunks.append(clean_wav)

        process_time = (time.time() - process_start) * 1000
        logger.debug(f"[Sanitize] Chunk {idx} processed in {process_time:.2f}ms")

    return clean_chunks, target_sample_rate

async def _broadcast_to_all(message: dict):
    """Send a JSON message to all connected /mic_input clients; drop dead sockets."""
    start_time = time.time()
    message_size = len(json.dumps(message))
    client_count = len(mic_clients)
    
    logger.debug(f"[WS BROADCAST] Broadcasting to {client_count} clients, message size: {message_size} bytes")
    logger.debug(f"[WS BROADCAST] Message type: {message.get('status', 'data')}")
    
    dead = []
    successful_sends = 0
    
    for ws in list(mic_clients):
        try:
            await ws.send_json(message)
            successful_sends += 1
            logger.debug(f"[WS BROADCAST] Sent to client: {ws.client}")
        except Exception as e:
            logger.warning(f"[WS BROADCAST] Dropping dead client {ws.client}: {e}")
            stats["errors"] += 1
            dead.append(ws)
    
    for ws in dead:
        _drop_dead(mic_clients, ws)
    
    elapsed = (time.time() - start_time) * 1000
    stats["messages_broadcast"] += 1
    logger.info(f"[WS BROADCAST] Completed: {successful_sends}/{client_count} successful, {len(dead)} dropped, {elapsed:.2f}ms")
    
    if dead:
        logger.warning(f"[WS BROADCAST] Dropped {len(dead)} dead connections")

@app.websocket("/mic_input")
async def mic_input_ws(websocket: WebSocket):
    global intro_broadcast_done
    connection_start = time.time()
    client_id = f"{websocket.client.host}:{websocket.client.port}" if websocket.client else "unknown"
    message_count = 0
    logger.info(f"[Mic WS] New connection attempt from: {client_id}")
    
    try:
        await websocket.accept()
        logger.info(f"[Mic WS] WebSocket accepted for: {client_id}")
        
        mic_clients.add(websocket)
        stats["connections_total"] += 1
        stats["connections_active"] = len(mic_clients)
        
        logger.info(f"[Mic WS] Client added to pool. Total: {stats['connections_total']}, Active: {stats['connections_active']}")

        if not intro_broadcast_done and len(mic_clients) == 1:
            logger.info("[Mic WS] First client connected - broadcasting intro...")
            intro_broadcast_done = True
            # asyncio.create_task(broadcast_intro("Hey this is Neha From Dataviv Technologies. How can I assist you today?"))
        
        async for message in websocket.iter_text():
            message_start = time.time()
            message_count += 1
            stats["messages_received"] += 1
            
            logger.debug(f"[Mic WS] Received message #{message_count} from {client_id}: {len(message)} chars")
            
            try:
                data = json.loads(message)
                logger.debug(f"[Mic WS] Parsed JSON data keys: {list(data.keys())}")
            except json.JSONDecodeError as e:
                logger.error(f"[Mic WS] Invalid JSON from {client_id}: {e}")
                stats["errors"] += 1
                continue

            text = data.get("text")
            if text:
                logger.info(f"[Mic WS] Text received from {client_id}: '{text[:100]}{'...' if len(text) > 100 else ''}'")
                await frontend_text_queue.put(text)
                logger.debug(f"[Mic WS] Text queued for processing. Queue size: {frontend_text_queue.qsize()}")
            else:
                logger.debug(f"[Mic WS] Message from {client_id} contains no text field")
            
            for key, value in data.items():
                if key != "text":
                    logger.debug(f"[Mic WS] Additional data from {client_id} - {key}: {type(value)} ({len(str(value))} chars)")
            
            elapsed = (time.time() - message_start) * 1000
            logger.debug(f"[Mic WS] Message #{message_count} processed in {elapsed:.2f}ms")

            
    except Exception as e:
        logger.exception(f"[Mic WS ERROR] Exception in connection {client_id}: {e}")
        stats["errors"] += 1
    finally:
        connection_duration = time.time() - connection_start
        _drop_dead(mic_clients, websocket)
        
        try:
            await websocket.close()
            logger.info(f"[Mic WS] Connection closed for {client_id}")
        except Exception as e:
            logger.warning(f"[Mic WS] Error closing websocket for {client_id}: {e}")
        
        logger.info(f"[Mic WS] Client {client_id} disconnected after {connection_duration:.2f}s, {message_count} messages")
        log_stats()

# async def broadcast_intro(intro_text: str):
#     """Stream intro TTS chunks with proper processing (matching main loop approach)."""
#     intro_start = time.time()
#     logger.info(f"[Intro] Starting streaming broadcast process")
#     logger.info(f"[Intro] Text: '{intro_text}'")
#     logger.info(f"[Intro] Active clients: {len(mic_clients)}")

#     if not mic_clients:
#         logger.warning(f"[Intro] No active clients to broadcast to")
#         return

#     try:
#         logger.info(f"[Intro] Generating TTS with neutral tone")
#         tts_start = time.time()
        
#         pcm_chunks = []
#         sample_rate = 22050
#         chunk_count = 0
        
#         async for chunk in generate_tts_chunks(intro_text, tone="neutral"):
#             chunk_count += 1
#             logger.debug(f"[Intro] Received TTS chunk #{chunk_count}")
            
#             if isinstance(chunk, tuple):
#                 chunk_bytes, sr = chunk
#                 pcm_chunks.append(chunk_bytes)
#                 sample_rate = sr
#             else:
#                 pcm_chunks.append(chunk)

#         tts_time = (time.time() - tts_start) * 1000
#         logger.info(f"[Intro] TTS generation complete in {tts_time:.2f}ms: {chunk_count} chunks, sample rate: {sample_rate}")

#         logger.info(f"[Intro] Processing complete audio for alignment")
#         process_start = time.time()
        
#         pcm_data = b"".join(pcm_chunks)
#         original_size = len(pcm_data)
#         pcm_data = pcm_data[: len(pcm_data) - (len(pcm_data) % 4)]
#         processed_size = len(pcm_data)
        
#         logger.debug(f"[Intro] PCM data: {original_size} -> {processed_size} bytes")
        
#         arr = np.frombuffer(pcm_data, dtype=np.float32)
        
#         nan_count = np.sum(np.isnan(arr))
#         inf_count = np.sum(np.isinf(arr))
#         if nan_count > 0 or inf_count > 0:
#             logger.warning(f"[Intro] Found {nan_count} NaN and {inf_count} infinite values in TTS")
        
#         arr = clean_float32_pcm(arr)
#         logger.info(f"[Intro PCM] dtype={arr.dtype}, shape={arr.shape}, min={arr.min():.4f}, max={arr.max():.4f}")
        
#         if sample_rate != target_sample_rate:
#             logger.debug(f"[Intro] Resampling from {sample_rate} to {target_sample_rate} Hz")
#             arr_resampled = librosa.resample(arr, orig_sr=sample_rate, target_sr=target_sample_rate)
#             arr_resampled = clean_float32_pcm(arr_resampled)
#         else:
#             arr_resampled = arr
        
#         # Convert to int16 PCM
#         resampled_int16 = (arr_resampled * 32767).astype(np.int16)
#         wav_buffer = io.BytesIO()
#         sf.write(wav_buffer, resampled_int16, target_sample_rate, format="WAV", subtype="PCM_16")
#         wav_buffer.seek(0)
#         wav_bytes = wav_buffer.read()
        
#         process_time = (time.time() - process_start) * 1000
#         logger.debug(f"[Intro] Audio processing took {process_time:.2f}ms")
        
#         logger.info(f"[Intro] Performing phoneme alignment")
#         align_start = time.time()
        
#         phonemes = await asyncio.to_thread(align_audio_with_transcript, wav_bytes, intro_text)
        
#         align_time = (time.time() - align_start) * 1000
#         logger.info(f"[Intro] Phoneme alignment complete in {align_time:.2f}ms, {len(phonemes)} phonemes")
        
#         logger.info("[Intro] Mapping phonemes to visemes")
#         visemes_sequence = map_phonemes_to_visemes(phonemes)
#         logger.info(f"[Intro] Viseme mapping complete, {len(visemes_sequence)} visemes")

#         total_samples = len(arr_resampled)
#         total_duration = total_samples / target_sample_rate
#         chunk_duration = total_duration / len(pcm_chunks) if pcm_chunks else 0
        
#         logger.info(f"[Intro] Audio timing: {total_duration:.2f}s total, {chunk_duration*1000:.2f}ms per chunk")
#         logger.info(f"[Intro] Streaming {len(pcm_chunks)} audio chunks with calculated visemes")
        
#         samples_streamed = 0
        
#         for i, original_chunk_bytes in enumerate(pcm_chunks):
#             chunk_start_time = time.time()
            
#             aligned_chunk = original_chunk_bytes[: len(original_chunk_bytes) - (len(original_chunk_bytes) % 4)]
#             if len(aligned_chunk) == 0:
#                 logger.warning(f"[Intro] Empty aligned chunk {i+1} - skipping")
#                 continue
            
#             # Convert chunk -> float32
#             chunk_arr = np.frombuffer(aligned_chunk, dtype=np.float32)
#             chunk_arr = clean_float32_pcm(chunk_arr)

#             # Resample if needed
#             if sample_rate != target_sample_rate:
#                 chunk_arr = librosa.resample(chunk_arr, orig_sr=sample_rate, target_sr=target_sample_rate)
#                 chunk_arr = clean_float32_pcm(chunk_arr)
            
#             chunk_samples = len(chunk_arr)
#             actual_chunk_duration = chunk_samples / target_sample_rate
            
#             current_time = samples_streamed / target_sample_rate
#             next_time = (samples_streamed + chunk_samples) / target_sample_rate

#             # Collect visemes for this chunk
#             chunk_visemes = []
#             for viseme in visemes_sequence:
#                 if (viseme['start'] < next_time and viseme['end'] > current_time):
#                     adjusted_viseme = viseme.copy()
#                     adjusted_viseme['start'] = max(0, viseme['start'] - current_time)
#                     adjusted_viseme['end'] = min(actual_chunk_duration, viseme['end'] - current_time)
#                     chunk_visemes.append(adjusted_viseme)
            
#             if not chunk_visemes:
#                 chunk_visemes = [{"viseme": "sil", "start": 0, "end": actual_chunk_duration}]
            
#             # ✅ Convert chunk to int16 PCM (same as main loop)
#             chunk_int16 = (chunk_arr * 32767).astype(np.int16)
#             chunk_bytes_final = chunk_int16.tobytes()
            
#             audio_b64 = base64.b64encode(chunk_bytes_final).decode("utf-8")
            
#             message_to_send = {
#                 "pcm_base64": audio_b64,
#                 "sample_rate": target_sample_rate,
#                 "visemes": chunk_visemes,
#                 "flag": 1,
#             }
            
#             logger.info(f"[Intro] Broadcasting chunk {i+1}/{len(pcm_chunks)}")
#             logger.debug(f"  Duration: {actual_chunk_duration*1000:.2f}ms")
#             logger.debug(f"  Visemes: {len(chunk_visemes)}")
            
#             await _broadcast_to_all(message_to_send)
#             stats["audio_chunks_processed"] += 1
            
#             elapsed = time.time() - chunk_start_time
#             sleep_time = max(0, (chunk_duration * STREAM_DELAY_FACTOR) - elapsed)
#             if sleep_time > 0:
#                 logger.debug(f"[Intro] Sleeping {sleep_time*1000:.2f}ms for audio-viseme sync")
#                 await asyncio.sleep(sleep_time)
            
#             samples_streamed += chunk_samples
            
#         logger.info(f"[Intro] Sending completion signal...")
#         await _broadcast_to_all({"status": "done"})

#         ready_msg = {"status": "mic_ready", "message": "Mic is now listening..."}
#         logger.info(f"[Intro] Sending ready signal: {ready_msg}")
#         await _broadcast_to_all(ready_msg)
        
#         total_time = (time.time() - intro_start) * 1000
#         stats["tts_generations"] += 1
        
#         logger.info("="*60)
#         logger.info(f"[Intro] STREAMING BROADCAST SUMMARY:")
#         logger.info(f"  Total chunks streamed: {len(pcm_chunks)}")
#         logger.info(f"  Sample rate: {target_sample_rate} Hz")
#         logger.info(f"  Total visemes: {len(visemes_sequence)}")
#         logger.info(f"  Total time: {total_time:.2f}ms")
#         logger.info(f"  Audio duration: {total_duration:.2f}s")
#         logger.info("="*60)
        
#     except Exception as e:
#         logger.exception(f"[Intro ERROR] Failed to broadcast intro: {e}")
#         stats["errors"] += 1
#         raise


async def main_interaction_loop():
    logger.info("[Main Loop] Starting main interaction loop")
    conversation_history = []
    current_language = "en"
    interaction_count = 0

    while True:
        try:
            logger.debug(f"[Main Loop] Waiting for user input...")
            loop_start = time.time()
            
            transcribed_text = await frontend_text_queue.get()
            interaction_count += 1
            
            logger.info(f"[Main Loop] Interaction #{interaction_count} starting")
            logger.info(f"[Main Loop] Queue wait time: {(time.time() - loop_start)*1000:.2f}ms")
            
            if not transcribed_text:
                logger.warning("[Main Loop] No audio captured. Please try again.")
                continue

            logger.info(f"[Main Loop] User input: '{transcribed_text}'")
            logger.debug(f"[Main Loop] Input length: {len(transcribed_text)} characters")
            
            if "exit" in transcribed_text.lower():
                logger.info("[Main Loop] Stop command detected - ending conversation")
                break

            lang_start = time.time()
            try:
                detected_lang = detect(transcribed_text)
                lang_time = (time.time() - lang_start) * 1000
                
                logger.debug(f"[Main Loop] Language detection took {lang_time:.2f}ms")
                
                if detected_lang != current_language:
                    logger.info(f"🌐 [Main Loop] Language switched from {current_language} to {detected_lang}")
                    current_language = detected_lang
                else:
                    logger.debug(f"[Main Loop] Language confirmed: {current_language}")
                    
            except Exception as e:
                logger.error(f"[LangDetect ERROR] Failed to detect language: {e}")
                detected_lang = "en"
                stats["errors"] += 1

            if "rag" in transcribed_text.lower():
                logger.info("📄 [Main Loop] RAG mode activated - triggering PDF upload")
                rag_start = time.time()
                
                try:
                    if open_pdf_dialog_and_store():
                        rag_time = (time.time() - rag_start) * 1000
                        stats["rag_queries"] += 1
                        logger.info(f"📚 [Main Loop] RAG document stored successfully in {rag_time:.2f}ms")
                    else:
                        logger.warning("[Main Loop] RAG document storage failed")
                        stats["errors"] += 1
                except Exception as e:
                    logger.error(f"[Main Loop RAG ERROR] {e}")
                    stats["errors"] += 1
                continue

            logger.debug("[Main Loop] Building conversation context")
            context_start = time.time()
            
            conversation_history.append({"User": transcribed_text})
            logger.debug(f"[Main Loop] Conversation history length: {len(conversation_history)}")
            
            history_context = " ".join(
                [f"{key}: {value}" for entry in conversation_history for key, value in entry.items()]
            )
            logger.debug(f"[Main Loop] History context length: {len(history_context)} characters")
            
            rag_context = ""
            rag_count = rag_collection.count()
            logger.debug(f"[Main Loop] RAG collection count: {rag_count}")
            
            if rag_count > 0:
                logger.info("[Main Loop] Retrieving RAG context")
                rag_start = time.time()
                rag_context = retrieve_rag_context(transcribed_text)
                rag_time = (time.time() - rag_start) * 1000
                logger.info(f"[Main Loop] RAG context retrieved in {rag_time:.2f}ms, length: {len(rag_context)}")
                
            if rag_context:
                history_context += f"\nRAG Context: {rag_context}"
                logger.debug(f"[Main Loop] Combined context length: {len(history_context)}")
                
            context_time = (time.time() - context_start) * 1000
            logger.debug(f"[Main Loop] Context building took {context_time:.2f}ms")

            logger.info("[Main Loop] Generating LLM response")
            llm_start = time.time()
            
            response_text, emotion, role = generate_llm_response(
                transcribed_text,
                history_context,
                language=current_language,
            )
            
            llm_time = (time.time() - llm_start) * 1000
            logger.info(f"[Main Loop] LLM response generated in {llm_time:.2f}ms")
            logger.info(f"[{role.upper()} MODE] Assistant ({emotion}): {response_text}")
            
            conversation_history.append({"Assistant": f"[{role}] {response_text}"})
            logger.debug(f"[Main Loop] Updated conversation history length: {len(conversation_history)}")

            logger.info(f"[Main Loop] Generating TTS for response with tone: {emotion or 'excited'}")
            tts_start = time.time()
            
            pcm_chunks = []
            sample_rate = 22050
            tts_chunk_count = 0

            sentences = [s.strip() for s in re.split(r'(?<=[,.?!])\s+', response_text) if s.strip()]
            
            for sentence in sentences:
                wav_file, sr = await generate_tts_chunks(sentence, tone=emotion or "excited")
                pcm_chunks.append(wav_file)
                sample_rate = sr
                logger.debug(f"[Main Loop] TTS chunk #{tts_chunk_count}: {wav_file}")
                #async for chunk_bytes, sr in generate_tts_chunks(sentence, tone=emotion or "excited"):
                #    tts_chunk_count += 1
                #    pcm_chunks.append(chunk_bytes)
                #    sample_rate = sr
                #    logger.debug(f"[Main Loop] TTS chunk #{tts_chunk_count}: {len(chunk_bytes)} bytes")

            tts_time = (time.time() - tts_start) * 1000
            logger.info(f"[Main Loop] TTS generation complete in {tts_time:.2f}ms, {tts_chunk_count} chunks")
            stats["tts_generations"] += 1

            # sanitize and resample AFTER collecting all chunks
            #clean_wav_chunks, sample_rate = sanitize_and_resample_wav_chunks(pcm_chunks, target_sample_rate=48000)

            pcm_data = {"chunks": pcm_chunks, "sample_rate": sample_rate}

            #logger.info("[Main Loop] Processing TTS audio for alignment")
            #process_start = time.time()
            
            #pcm_data = b"".join(pcm_chunks)
            #original_size = len(pcm_data)
            #pcm_data = pcm_data[: len(pcm_data) - (len(pcm_data) % 4)]
            #processed_size = len(pcm_data)
            
            #logger.debug(f"[Main Loop] PCM data: {original_size} -> {processed_size} bytes")
            
            #arr = np.frombuffer(pcm_data, dtype=np.float32)
            
            #nan_count = np.sum(np.isnan(arr))
            #inf_count = np.sum(np.isinf(arr))
            #if nan_count > 0 or inf_count > 0:
            #    logger.warning(f"[Main Loop] Found {nan_count} NaN and {inf_count} infinite values in TTS")
            
            #arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            #arr = np.clip(arr, -1.0, 1.0)
            #logger.info(f"[Main PCM] dtype={arr.dtype}, shape={arr.shape}, min={arr.min():.4f}, max={arr.max():.4f}")

            #logger.debug(f"[Main Loop] Resampling from {sample_rate} to {target_sample_rate} Hz")
            #arr_resampled = librosa.resample(arr, orig_sr=sample_rate, target_sr=target_sample_rate)
            #resampled_bytes = (arr_resampled * 32767).astype(np.int16).tobytes()

            #logger.debug("[Main Loop] Creating WAV for alignment")
            #wav_buffer = io.BytesIO()
            #sf.write(
            #    wav_buffer,
            #    np.frombuffer(resampled_bytes, dtype=np.int16),
            #    target_sample_rate,
            #    format="WAV",
            #    subtype="PCM_16",
            #)
            #wav_buffer.seek(0)
            #wav_bytes = wav_buffer.read()
            #sample_rate = target_sample_rate
            
            #process_time = (time.time() - process_start) * 1000
            #logger.debug(f"[Main Loop] Audio processing took {process_time:.2f}ms")

            logger.info("[Main Loop] Performing phoneme alignment")
            align_start = time.time()
            
            #phonemes = await asyncio.to_thread(align_audio_with_transcript, wav_bytes, response_text)
            #phonemes = await asyncio.to_thread(align_audio_with_transcript, pcm_data, sentences)

            # perform alignment and streaming
            utterance_idx = 0
            total_sentences = len(sentences)
            async for phonemes, audio in align_audio_with_transcript(pcm_data, sentences):
                #align_stop = time.time() 
                #align_time = (align_stop - align_start) * 1000
                #logger.info(f"[Main Loop] Phoneme alignment complete in {align_time:.2f}ms, {len(phonemes)} phonemes")
            
                logger.info("[Main Loop] Mapping phonemes to visemes")
                visemes_sequence = map_phonemes_to_visemes(phonemes)
                logger.info(f"[Main Loop] Viseme mapping complete, {len(visemes_sequence)} visemes")

                total_chunks = len(pcm_data["chunks"])
                total_visemes = len(visemes_sequence)
                #viseme_per_chunk = max(1, total_visemes // total_chunks) if total_chunks else 1
                
                logger.info(f"[Main Loop] Streaming {total_chunks} audio chunks with {total_visemes} visemes")
                
                interrupted = False
                stream_start = time.time()
            
                #total_samples = len(b"".join(pcm_chunks)) // 4  
                #total_duration = total_samples / sample_rate  
                #chunk_duration = total_duration / len(pcm_chunks) if pcm_chunks else 0  
                
                #logger.info(f"[Main Loop] Audio timing: {total_duration:.2f}s total, {chunk_duration*1000:.2f}ms per chunk")
            
            #for i, chunk_bytes in enumerate(pcm_chunks):
                chunk_start_time = time.time()
                
                if not user_audio_queue.empty():
                    logger.warning("🎤 [Main Loop] User spoke during TTS, interrupting...")
                    temp_path = await user_audio_queue.get()
                    
                    interrupt_start = time.time()
                    new_input = await transcribe_audio_file(temp_path, language="en")
                    interrupt_time = (time.time() - interrupt_start) * 1000
                    
                    logger.info(f"[Main Loop] Interruption processed in {interrupt_time:.2f}ms")
                    logger.info(f"[Main Loop] New input: '{new_input}'")
                    transcribed_text = new_input
                    interrupted = True
                    break

                #start = i * viseme_per_chunk
                #end = start + viseme_per_chunk
                #viseme_chunk = visemes_sequence[start:end]

                audio_b64 = base64.b64encode(audio).decode("utf-8")
                
                #logger.debug(f"[Main Loop] Streaming chunk {i+1}/{total_chunks}, {len(chunk_bytes)} bytes, {len(viseme_chunk)} visemes")
                await _broadcast_to_all({
                    "pcm_base64": audio_b64,
                    "sample_rate": sample_rate,
                    "visemes": visemes_sequence,
                    "flag": 1,
                    "utterance_index": utterance_idx,
                    "is_last": (utterance_idx == total_sentences - 1)
                })
                utterance_idx += 1
                
                elapsed = time.time() - chunk_start_time
                #sleep_time = max(0, (chunk_duration * STREAM_DELAY_FACTOR) - elapsed)
                #if sleep_time > 0:
                #    logger.debug(f"[Main Loop] Sleeping {sleep_time*1000:.2f}ms for audio-viseme sync")
                #    await asyncio.sleep(sleep_time)  
                
            if not interrupted:
                logger.info("[Main Loop] Audio streaming completed without interruption")
                await _broadcast_to_all({"status": "done"})
            else:
                logger.info("[Main Loop] Audio streaming interrupted by user")
                
            stream_time = (time.time() - stream_start) * 1000
            total_interaction_time = (time.time() - loop_start) * 1000
            
            logger.info(f"[Main Loop] Interaction #{interaction_count} complete:")
            logger.info(f"  - Stream time: {stream_time:.2f}ms")
            logger.info(f"  - Total time: {total_interaction_time:.2f}ms")
            logger.info(f"  - Chunks sent: {total_chunks}")
            logger.info(f"  - Interrupted: {interrupted}")
            
            if interaction_count % 5 == 0:
                log_stats()
                
        except asyncio.CancelledError:
            logger.info("[Main Loop] Main interaction loop cancelled")
            break
        except Exception as e:
            logger.exception(f"[Main Loop ERROR] Unexpected error in interaction #{interaction_count}: {e}")
            stats["errors"] += 1
    
    logger.info(f"[Main Loop] Ending after {interaction_count} interactions")
    log_stats()


if __name__ == "__main__":
    startup_time = time.time()
    logger.info("="*60)
    logger.info("APPLICATION STARTUP")
    logger.info(f"Startup time: {datetime.now()}")
    logger.info("="*60)
    
    try:
        loop = asyncio.get_event_loop()
        logger.info("Event loop obtained")

        logger.info("Setting up FastAPI server")
        config = uvicorn.Config(app, host="0.0.0.0", port=9002, log_level="info")
        server = uvicorn.Server(config)
        logger.info("Server configuration complete")
        
        logger.info("Starting FastAPI server...")
        server_task = loop.create_task(server.serve())
        logger.info("FastAPI server task created")

        logger.info("Waiting for server startup and client connections...")
        loop.run_until_complete(asyncio.sleep(2)) 

        logger.info("Starting VAD listener task...")
        vad_task = loop.create_task(vad_listener_task())
        logger.info("VAD listener task created")

        startup_complete_time = (time.time() - startup_time) * 1000
        logger.info(f"Startup completed in {startup_complete_time:.2f}ms")
        logger.info("="*60)

        logger.info("Starting main interaction loop...")
        loop.run_until_complete(main_interaction_loop())
        
    except KeyboardInterrupt:
        logging.info("Shutting down gracefully...")