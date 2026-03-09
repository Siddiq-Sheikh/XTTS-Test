import os
import time
import torch
import queue
import threading
import numpy as np
import sounddevice as sd
from huggingface_hub import snapshot_download

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

class RealTimeXTTSAgent:
    def __init__(self, speaker_name="Ana Florence", language="en"):
        self.language = language
        self.sample_rate = 24000
        
        print("\n>> [System] Locating XTTSv2 Model...")
        checkpoint_path = snapshot_download("coqui/XTTS-v2")
        
        print(">> [System] Booting Voice Agent and locking model into VRAM...")
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f">> [System] Engine routed to: {self.device.upper()}")

        config = XttsConfig()
        config.load_json(os.path.join(checkpoint_path, "config.json"))
        self.model = Xtts.init_from_config(config)
        self.model.load_checkpoint(config, checkpoint_dir=checkpoint_path, use_deepspeed=False)
        self.model.to(self.device)
        
        print(f">> [System] Loading built-in speaker profile for: '{speaker_name}'...")
        try:
            speaker_data = self.model.speaker_manager.speakers[speaker_name]
            self.gpt_cond_latent = speaker_data["gpt_cond_latent"]
            self.speaker_embedding = speaker_data["speaker_embedding"]
        except KeyError:
            print(f"⚠️ Error: Speaker '{speaker_name}' not found!")
            self.gpt_cond_latent, self.speaker_embedding = None, None
            
        print(">> [System] XTTS Voice Agent is online and listening.\n")

    def speak(self, text: str):
        if not text.strip() or self.gpt_cond_latent is None:
            return
            
        print(f"🎙️ Agent: '{text}'")
        start_time = time.perf_counter()
        ttfa_captured = False

        # 1. Setup the Thread-Safe Bucket (Queue)
        audio_queue = queue.Queue()
        playback_finished = threading.Event()

        # 2. Define the Consumer: A dedicated background worker for the speaker
        def audio_worker():
            with sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype='float32') as stream:
                # Pre-buffer: Wait until the GPU throws at least 2 chunks in the bucket before starting
                while audio_queue.qsize() < 2 and not playback_finished.is_set():
                    time.sleep(0.05)
                
                while True:
                    try:
                        # Grab the next chunk from the bucket
                        data = audio_queue.get(timeout=0.1)
                        if data is None: # This is our signal that the sentence is over
                            break
                        stream.write(data)
                    except queue.Empty:
                        if playback_finished.is_set():
                            break

        # 3. Start the background speaker thread
        worker = threading.Thread(target=audio_worker)
        worker.start()

        # 4. The Producer: Run the GPU inference on the main thread
        chunks = self.model.inference_stream(
            text, 
            self.language, 
            self.gpt_cond_latent, 
            self.speaker_embedding
        )

        for chunk in chunks:
            if not ttfa_captured:
                ttfa = time.perf_counter() - start_time
                print(f"   ⏱️ [Latency] Time to First Audio: {ttfa:.4f}s")
                ttfa_captured = True
            
            if torch.is_tensor(chunk):
                chunk = chunk.cpu().numpy()
                
            # Toss the generated audio straight into the bucket
            audio_queue.put(chunk)

        # 5. Clean up: Tell the worker we are done generating
        playback_finished.set()
        audio_queue.put(None) # Drop the poison pill to stop the thread
        worker.join()

# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------
if __name__ == "__main__":
    agent = RealTimeXTTSAgent(speaker_name="Ana Florence")
    
    agent.speak("Hello! I am completely loaded into your RTX 2060 memory.")
    time.sleep(1)
    agent.speak("By using a multi-threaded producer consumer queue, my audio playback is now completely decoupled from my inference times.")
    time.sleep(1)
    agent.speak("The morning sun filters slowly through the tall ancient oak trees, bringing light to the dark woods.")