# XTTS-Test
# 🎙️ Real-Time XTTS Voice Agent

A low-latency, real-time text-to-speech agent powered by [Coqui XTTSv2](https://huggingface.co/coqui/XTTS-v2), featuring a multi-threaded producer-consumer architecture that fully decouples GPU inference from audio playback for smooth, uninterrupted speech synthesis.

---

## ✨ Features

- **Real-time streaming TTS** — Audio playback begins before inference is complete
- **Producer-Consumer Architecture** — A thread-safe queue decouples GPU generation from speaker output, eliminating stuttering
- **Pre-buffering** — Waits for an initial buffer of audio chunks before playback starts to prevent underruns
- **Built-in speaker profiles** — Supports XTTSv2's bundled voice embeddings (e.g. `Ana Florence`) with no reference audio needed
- **CUDA accelerated** — Automatically routes to GPU if available, falls back to CPU gracefully
- **Latency tracking** — Logs Time-to-First-Audio (TTFA) for every utterance

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                    Main Thread                       │
│                                                     │
│  Text Input ──► XTTSv2 inference_stream() [GPU]    │
│                        │                            │
│                  audio chunks                       │
│                        ▼                            │
│              ┌─────────────────┐                   │
│              │  Thread-Safe    │                   │
│              │     Queue       │  ◄── Pre-buffer   │
│              └────────┬────────┘      (2 chunks)   │
└───────────────────────┼─────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────┐
│               Background Worker Thread               │
│                                                     │
│         sounddevice.OutputStream ──► 🔊 Speaker     │
└─────────────────────────────────────────────────────┘
```

The GPU inference (producer) and audio playback (consumer) run concurrently. A `None` poison pill signals the worker thread to shut down cleanly once generation is complete.

---

## 📋 Requirements

- Python 3.9+
- CUDA-capable GPU recommended (tested on RTX 2060+)
- [Coqui TTS](https://github.com/coqui-ai/TTS)

---

## 🚀 Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-username/realtime-xtts-agent.git
cd realtime-xtts-agent
```

**2. Install dependencies**
```bash
pip install TTS torch sounddevice huggingface_hub numpy
```

> For CUDA support, install the appropriate [PyTorch version](https://pytorch.org/get-started/locally/) for your system before the step above.

**3. Run the agent**
```bash
python agent.py
```

The XTTSv2 model (~2GB) will be downloaded automatically from Hugging Face on first run.

---

## 🎛️ Usage

```python
from agent import RealTimeXTTSAgent

# Initialize with a built-in speaker voice
agent = RealTimeXTTSAgent(speaker_name="Ana Florence", language="en")

# Speak any text — playback starts streaming immediately
agent.speak("Hello! Real-time TTS is now running on your machine.")
```

### Available Built-in Speakers

XTTSv2 ships with several built-in speaker profiles. To list all available speakers after loading the model:

```python
print(list(agent.model.speaker_manager.speakers.keys()))
```

### Custom Voice Cloning

To use your own voice reference audio instead of a built-in speaker, replace the speaker loading block with:

```python
self.gpt_cond_latent, self.speaker_embedding = self.model.get_conditioning_latents(
    audio_path=["path/to/your/reference.wav"]
)
```

---

## ⚙️ Configuration

| Parameter | Default | Description |
|---|---|---|
| `speaker_name` | `"Ana Florence"` | Built-in XTTSv2 speaker profile name |
| `language` | `"en"` | Target language code (`en`, `es`, `fr`, `de`, etc.) |
| `sample_rate` | `24000` | Audio output sample rate in Hz |

---

## 📊 Performance

The agent prints **Time-to-First-Audio (TTFA)** latency for each utterance:

```
🎙️ Agent: 'Hello! I am completely loaded into your RTX 2060 memory.'
   ⏱️ [Latency] Time to First Audio: 0.3821s
```

Typical TTFA on an RTX 2060 is **~0.3–0.6 seconds** for short sentences.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `TTS` | XTTSv2 model and inference |
| `torch` | GPU acceleration |
| `sounddevice` | Real-time audio output stream |
| `huggingface_hub` | Model weight downloading |
| `numpy` | Audio tensor conversion |
| `threading` / `queue` | Producer-consumer concurrency |

---

## 📄 License

This project is released under the **MIT License**. Note that the XTTSv2 model weights are governed by Coqui's [model license](https://huggingface.co/coqui/XTTS-v2) — please review it before any commercial use.

---

## 🙏 Acknowledgements

- [Coqui TTS](https://github.com/coqui-ai/TTS) for the XTTSv2 model
- [Hugging Face](https://huggingface.co/coqui/XTTS-v2) for hosting the model weights
