# Gemma 4

*Google DeepMind · Release 31.03.2026 (12B: 03.06.2026) · Apache 2.0 · Trainings-Cutoff Januar 2025 · 140+ Sprachen · 262k Vokabular · Stand Dezember 2026*

**Merkmale:** gemma4 · Apache 2.0 · Multimodal · Thinking Mode · Function Calling · Hybrid Attention

## Architektur & Parameter

### Gemma 4 E2B (Dense)

- **Effektive Parameter:** 2,3 B
- **Gesamt (+ Embeddings):** 5,1 B
- **Layer (lokal · global):** 35 (28 · 7)
- **KV-Heads lokal / global:** 1 / 1
- **KV-Sharing:** 20 von 35 Layern
- **Kontextfenster:** 128k Token
- **Sliding Window:** 512 Token
- **KV-Cache (F16):** 6 KB/Token + 6 MB fix
- **Vokabular:** 262.144
- **Modalitäten:** Text · Bild · Audio
- **Vision-Encoder:** ~150 M
- **Audio-Encoder:** ~300 M
- **Besonderheit:** PLE (Per-Layer Emb.)

### Gemma 4 E4B (Dense)

- **Effektive Parameter:** 4,5 B
- **Gesamt (+ Embeddings):** 8 B
- **Layer (lokal · global):** 42 (35 · 7)
- **KV-Heads lokal / global:** 2 / 2
- **KV-Sharing:** 18 von 42 Layern
- **Kontextfenster:** 128k Token
- **Sliding Window:** 512 Token
- **KV-Cache (F16):** 16 KB/Token + 20 MB fix
- **Vokabular:** 262.144
- **Modalitäten:** Text · Bild · Audio
- **Vision-Encoder:** ~150 M
- **Audio-Encoder:** ~300 M
- **Besonderheit:** PLE (Per-Layer Emb.)

### Gemma 4 12B Unified (Dense)

- **Parameter gesamt:** 11,95 B
- **Release:** 03.06.2026
- **Layer (lokal · global):** 48 (40 · 8)
- **KV-Heads lokal / global:** 8 / 1
- **Kontextfenster:** 256k Token
- **Sliding Window:** 1.024 Token
- **KV-Cache (F16):** 16 KB/Token + 320 MB fix
- **Vokabular:** 262.144
- **Modalitäten:** Text · Bild · Audio
- **Encoder:** keine (mmproj ~0,18 GB)
- **Besonderheit:** Encoder-frei, kein PLE

### Gemma 4 26B A4B (MoE 8/128)

- **Aktive Parameter:** 3,8 B
- **Parameter gesamt:** 25,2 B
- **Experten:** 8 aktiv / 128 + 1 shared
- **Layer (lokal · global):** 30 (25 · 5)
- **KV-Heads lokal / global:** 8 / 2
- **Kontextfenster:** 256k Token
- **Sliding Window:** 1.024 Token
- **KV-Cache (F16):** 20 KB/Token + 200 MB fix
- **Vokabular:** 262.144
- **Modalitäten:** Text · Bild
- **Vision-Encoder:** ~550 M

### Gemma 4 31B (Dense)

- **Parameter gesamt:** 30,7 B
- **Layer (lokal · global):** 60 (50 · 10)
- **KV-Heads lokal / global:** 16 / 4
- **Kontextfenster:** 256k Token
- **Sliding Window:** 1.024 Token
- **KV-Cache (F16):** 80 KB/Token + 800 MB fix
- **Vokabular:** 262.144
- **Modalitäten:** Text · Bild
- **Vision-Encoder:** ~550 M

### EmbeddingGemma 2 (Embedding)

- **Parameter gesamt:** 740 M
- **Aufteilung:** 270 M Text · 170 M Vision · 300 M Audio
- **Release:** 06.10.2026
- **Layer:** 24 (lokal:global 5:1)
- **Eingabe-Kontext:** 8.192 Token
- **Sliding Window:** 1.024 Token
- **Embedding-Dimension:** 768 (MRL 512/256/128)
- **Modalitäten:** Text · Bild · Audio · Video
- **GGUF (BF16):** 0,56 GB + mmproj 0,98 GB

## VRAM-Kompatibilität (Q4_K_M, 8k Kontext)

| Modell | Typ | VRAM Q4 + 8k | 6 GB VRAM (z. B. NVIDIA A2000) | 12 GB VRAM (z. B. RTX 3060 Ti) | 16 GB VRAM (z. B. RTX 4060 Ti) | 24 GB VRAM (z. B. Intel Arc Pro B60) | CPU · 16 GB RAM (z. B. Ryzen 7 (AM4)) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 E2B (5,1 B) | Dense | ~4,3 GB | **Gut**: Nur Text ~4,3 GB; mit mmproj (~0,9 GB) ~5,2 GB, dann knapp | **Sehr komfortabel**: Voller 128k-Kontext kostet nur ~0,8 GB KV-Cache | **Sehr komfortabel**: Viel Reserve für parallele Anfragen | **Sehr komfortabel**: Platz für mehrere parallel laufende Agenten | **Gut nutzbar**: ~12–15 Tok/Sek (Schätzung) · Modell passt komplett in RAM, ~11 GB frei |
| Gemma 4 E4B (8 B) | Dense | ~6,1 GB | **Grenzbereich**: Q4_K_M passt nicht; mit UD-Q4_K_XL (4,2 GB) oder QAT-Q4_0 (5,2 GB) ohne mmproj | **Komfortabel**: 128k-Kontext in F16 ~8,1 GB, mmproj passt dazu | **Sehr komfortabel**: Großer Puffer für Kontext und Bilder | **Sehr komfortabel**: Großer Puffer für Kontext und Bilder | **Akzeptabel**: ~8–10 Tok/Sek (Schätzung) · belegt gut ein Drittel des RAM; träge bei Bildern |
| Gemma 4 12B (Unified) | Dense | ~8,3 GB | **Nicht möglich**: Schon die Q4-Gewichte (7,4 GB) sind größer als der VRAM | **Gut**: Bis ~64k Kontext inkl. mmproj (~9,5 GB); 128k knapp (~10,5 GB), mit q4_0-KV entspannt | **Sweet-Spot**: Voller 256k-Kontext in F16 ~12,6 GB inkl. Audio/Bild | **Sehr komfortabel**: Platz für Q8_0 (~13 GB) oder parallele Slots | **Träge**: ~4–6 Tok/Sek (Schätzung) · ~8–9 GB belegt, Rest bleibt für das System |
| Gemma 4 26B A4B (MoE) | MoE 8/128 | ~17 GB | **Nicht möglich**: VRAM viel zu klein (nur mit Expert-Offload in den RAM) | **Nicht möglich**: VRAM zu klein (nur mit Expert-Offload in den RAM) | **Grenzbereich**: Q4_K_M passt nicht; UD-Q3_K_M (12,7 GB) oder IQ4_XS (13,6 GB) mit kurzem Kontext | **Sehr gut**: ~18 GB inkl. mmproj bei 8k; 128k in F16 ~20,6 GB | **Nicht möglich (Q4)**: Q4 sprengt 16 GB RAM; UD-IQ2_M (10 GB) passt, läuft dank ~4 B aktiv brauchbar |
| Gemma 4 31B (Dense) | Dense | ~19,5 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM zu klein | **Nicht möglich**: Schon die Q4-Gewichte (18,3 GB) passen nicht | **Knapp**: 8k–32k mit F16-KV (19,5–21,4 GB); 128k nur mit q4_0-KV (~21 GB); mmproj +1,2 GB | **Nicht möglich**: RAM reicht bei Weitem nicht aus |
| EmbeddingGemma 2 (740 M) | Embedding | ~0,6 GB | **Problemlos**: Text-Modell BF16 0,56 GB; mit mmproj für Bild/Audio ~1,5 GB | **Problemlos**: Läuft gut neben einem Chat-Modell (RAG) | **Problemlos**: Läuft gut neben einem Chat-Modell (RAG) | **Problemlos**: Läuft gut neben einem Chat-Modell (RAG) | **Gut nutzbar**: Für Embeddings auf der CPU ausreichend schnell |

## Modalitäten & Fähigkeiten

| Modell | Text | Bild | Audio | Video | Thinking | Function Calling | Kontext | Sprachen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 E2B | ✅ | ✅ | ✅ | ◐ (als Einzel-Frames, max. 60 s bei 1 fps) | ✅ | ✅ | 128k | 35+ |
| Gemma 4 E4B | ✅ | ✅ | ✅ | ◐ (als Einzel-Frames, max. 60 s bei 1 fps) | ✅ | ✅ | 128k | 35+ |
| Gemma 4 12B | ✅ | ✅ | ✅ | ◐ (als Einzel-Frames, max. 60 s bei 1 fps) | ✅ | ✅ | 256k | 35+ |
| Gemma 4 26B A4B | ✅ | ✅ | ❌ | ◐ (als Einzel-Frames, max. 60 s bei 1 fps) | ✅ | ✅ | 256k | 35+ |
| Gemma 4 31B | ✅ | ✅ | ❌ | ◐ (als Einzel-Frames, max. 60 s bei 1 fps) | ✅ | ✅ | 256k | 35+ |
| EmbeddingGemma 2 | ✅ | ✅ | ✅ | ◐ (als Frames, 140 Token pro Frame) | ❌ | ❌ | 8k | 100+ |

## Quantisierungen

| Modell | Format | Variante | Gewichte | Hinweis |
| --- | --- | --- | --- | --- |
| 26B-A4B | GGUF · Unsloth Dynamic | UD-Q2_K_XL | 10,5 GB | Noch kleiner: UD-IQ2_M 10,0 GB, UD-IQ2_XXS 9,9 GB |
| 26B-A4B | GGUF · Unsloth Dynamic | UD-Q3_K_M | 12,7 GB | Für 16-GB-GPUs mit kurzem Kontext |
| 26B-A4B | GGUF · Unsloth Dynamic | UD-Q4_K_M | 16,9 GB | Empfohlen für 24-GB-GPUs |
| 26B-A4B | GGUF · Unsloth Dynamic | UD-Q5_K_M | 21,2 GB |   |
| 26B-A4B | GGUF | Q8_0 | 26,9 GB |   |
| 26B-A4B | BF16 | — | 50,5 GB | Volles Gewicht |
| 31B | GGUF | Q4_K_M | 18,3 GB | Q4_0 17,3 GB · IQ4_XS 16,4 GB |
| 12B | GGUF | Q4_K_M | 7,4 GB |   |
| E4B | GGUF | Q4_K_M | 5,3 GB | UD-Q4_K_XL (QAT-Basis) 4,2 GB |
| E2B | GGUF | Q4_K_M | 3,4 GB |   |
| E2B | QAT Q4_0 GGUF (offiziell) | -qat-q4_0-gguf | 3,35 GB | + mmproj 0,99 GB |
| E4B | QAT Q4_0 GGUF (offiziell) | -qat-q4_0-gguf | 5,16 GB | + mmproj 0,99 GB |
| 12B | QAT Q4_0 GGUF (offiziell) | -qat-q4_0-gguf | 6,98 GB | + mmproj 0,18 GB |
| 26B-A4B | QAT Q4_0 GGUF (offiziell) | -qat-q4_0-gguf | 14,44 GB | + mmproj 1,20 GB · kleiner als UD-Q4_K_M |
| 31B | QAT Q4_0 GGUF (offiziell) | -qat-q4_0-gguf | 17,65 GB | + mmproj 1,20 GB |
| E2B | QAT W4A16 (offiziell) | -qat-w4a16-ct | 8,3 GB | −19 % ggü. BF16 (Embeddings bleiben groß) |
| E4B | QAT W4A16 (offiziell) | -qat-w4a16-ct | 11,5 GB | −28 % ggü. BF16 |
| 12B | QAT W4A16 (offiziell) | -qat-w4a16-ct | 10,3 GB | −57 % ggü. BF16 |
| 31B | QAT W4A16 (offiziell) | -qat-w4a16-ct | 23,3 GB | −63 % ggü. BF16 |
| E2B | Mobile QAT (offiziell) | -qat-mobile-ct | 2,7 GB | 3,8× kleiner als BF16 |
| E4B | Mobile QAT (offiziell) | -qat-mobile-ct | 3,7 GB | 4,3× kleiner als BF16 |
| 26B-A4B / 31B | MTP-Drafter GGUF | mtp-…-Q8_0 | 0,46 / 0,51 GB | Für Speculative Decoding, BF16 0,86 / 0,95 GB |
| E2B / E4B | MTP-Drafter (offiziell) | -it-assistant | 0,16 GB | 78 M Parameter, BF16 |
| EmbeddingGemma 2 | GGUF | Q8_0 | 0,31 GB | + mmproj Q8_0 0,55 GB für Bild/Audio |

## Kontextabhängiger VRAM-Bedarf (Gemma 4 31B, Q4_K_M)

| Kontextlänge | KV-Cache F16 | KV-Cache q4_0 | Gesamt (F16-KV) | Gesamt (q4_0-KV) |
| --- | --- | --- | --- | --- |
| 4k | 1,1 GB | 0,3 GB | ~19,2 GB | ~18,4 GB |
| 32k | 3,3 GB | 0,9 GB | ~21,4 GB | ~19,0 GB |
| 64k | 5,8 GB | 1,6 GB | ~23,9 GB | ~19,8 GB |
| 128k | 10,8 GB | 3,0 GB | ~29,0 GB | ~21,2 GB |
| 256k | 20,8 GB | 5,8 GB | ~39,1 GB | ~24,2 GB |

Die Werte sind wie im VRAM-Rechner gerechnet. Sie enthalten 18,3 GB Gewichte, den KV-Cache der 10 globalen Layer (80 KB/Token in F16), den festen Cache der 50 Sliding-Window-Layer (~800 MB), den Compute-Puffer und 0,5 GB Overhead für einen Slot. Das mmproj für Bilder (+1,2 GB) ist nicht enthalten.

## Deployment

### Einfachste Option (Ollama)

- **E4B (Standard):** ollama run gemma4
- **12B:** ollama run gemma4:12b
- **26B-A4B:** ollama run gemma4:26b
- **31B:** ollama run gemma4:31b
- **QAT-Varianten:** gemma4:12b-it-qat usw.

### Day-0-Support (LM Studio)

- **Alle 5 Größen:** GUI-gestützt, GGUF direkt wählbar

### KV-Optimierung (llama.cpp)

- **KV-Quantisierung:** --cache-type-k q4_0 --cache-type-v q4_0
- **31B Tipp:** -np 1 ← SWA-Cache ~1,2 statt ~3,5 GB

### MTP-Drafter (llama.cpp)

- **Draft-Modell:** --model-draft mtp-gemma-4-…-it.gguf
- **Modus:** --spec-type draft-mtp --spec-draft-n-max 2
- **Gewinn:** ~1,4–2,2× (Unsloth-Angabe)
- **Zusatz-VRAM:** 0,06–0,5 GB

### Single-GPU (E4B) (vLLM)

- **Befehl:** vllm serve google/gemma-4-E4B-it --max-model-len 131072

### Multi-GPU (31B, 2× A100/H100) (vLLM)

- **Tensor Parallel:** --tensor-parallel-size 2
- **GPU-Auslastung:** --gpu-memory-utilization 0.90
- **Kontextlimit:** --max-model-len 32768

### Tool Use & Thinking (vLLM)

- **Tool Calling:** --enable-auto-tool-choice --tool-call-parser gemma4
- **Thinking Mode:** --reasoning-parser gemma4
- **Chat-Template:** --chat-template ...gemma4.jinja

### KV-Cache & Vision (vLLM)

- **fp8 KV-Cache:** --kv-cache-dtype fp8 (−50 %)
- **Vision-Tokens:** 70 / 140 / 280* / 560 / 1120
- **Vision-Flag:** --mm-processor-kwargs '{"max_soft_tokens":560}'
- **Bild-Limit:** --limit-mm-per-prompt '{"image":4}'

### Speculative Decoding (vLLM)

- **E2B / E4B:** 2–4 Spec-Tokens
- **12B / 26B-A4B / 31B:** 4–8 Spec-Tokens
- **Flag:** --speculative-config '{"model":"...-assistant","num_speculative_tokens":4}'

> **Hinweise:**  
>  · VRAM-Werte gelten für Q4_K_M mit 8k Kontext (F16-KV), Compute-Puffer und 0,5 GB Overhead, ohne mmproj. Sie sind wie im Rechner in GiB gerechnet; Dateigrößen in der Quantisierungstabelle sind GB (10⁹ Byte) wie auf Hugging Face.  
>  · Sliding-Window-Layer cachen höchstens 512 (E2B/E4B) bzw. 1.024 Token. Mit dem Kontext wächst nur der KV-Cache der globalen Layer, deshalb bleibt der KV-Bedarf trotz 256k Kontext moderat.  
>  · E2B und E4B nutzen *Per-Layer Embeddings (PLE)*. Ein Großteil der Parameter steckt in Embeddings; die effektive Rechenlast ist wesentlich kleiner als die Gesamtparameter suggerieren.  
>  · 26B A4B: MoE mit 1 geteiltem Experten + 8 gerouteten Experten pro Layer (de facto 9 FFN-Blöcke aktiv). GGUF-Metadaten zählen nur die 8 gerouteten; VRAM kann minimal unterschätzt werden.  
>  · Video läuft über Einzel-Frames (max. 60 s bei 1 fps), kein nativer Video-Stream. Audio ist auf 30 s pro Clip begrenzt und nur bei E2B, E4B und 12B verfügbar.  
>  · Gemma 4 12B Unified ist seit 03.06.2026 offiziell und steht in der Modellkarte. Es hat keine eigenen Vision- und Audio-Encoder: Bild-Patches und Audio gehen über lineare Schichten direkt in den Decoder. Das mmproj-GGUF ist deshalb nur ~0,18 GB groß.  
>  · In den globalen Layern von 12B, 26B A4B und 31B sind Key und Value identisch (`attention_k_eq_v`) und haben nur 1, 2 bzw. 4 KV-Heads. llama.cpp legt trotzdem K und V getrennt im Cache ab; die KV-Werte oben sind so gerechnet.  
>  · E2B und E4B teilen den KV-Cache über die letzten 20 bzw. 18 Layer (KV-Sharing). Nur 15 bzw. 24 Layer halten einen eigenen Cache.  
>  · Alle Modelle teilen dasselbe Vokabular (262k Token) und die Hybrid-Attention-Architektur (lokales Sliding-Window + globale Attention).  
>  · KV-Cache der 31B: ~80 KB/Token für die globalen Layer (F16, q4_0 ~22 KB) plus fest ~800 MB für die Sliding-Window-Layer. Würden alle 60 Layer den vollen Kontext cachen (z. B. mit `--swa-full`), wären es ~0,86 MB/Token.  
>  · llama-server mit mehreren Slots (`-np 4`) legt den Sliding-Window-Cache pro Slot an. Bei der 31B wächst er dadurch von ~1,2 auf ~3,5 GB (inkl. Ubatch-Reserve).  
>  · QAT-Checkpoints sind offizielle Google-Quantisierungen (Q4_0-GGUF für llama.cpp, W4A16 für vLLM, Mobile-Varianten für E2B/E4B), der Qualitätsverlust ist geringer als bei nachträglicher Quantisierung. Seit 16.04.2026 gibt es zusätzlich MTP-Drafter (`-assistant`), inzwischen für alle fünf Größen.  
>  · EmbeddingGemma 2 (06.10.2026) basiert auf der Gemma-4-Architektur und bildet Text, Bild, Audio und Video in einen gemeinsamen 768-dimensionalen Vektorraum ab. Für reine Text-Embeddings reicht das 270-M-Textmodell ohne mmproj. llama.cpp unterstützt es (`gemma-embedding2`).  
>  · Vision-Token-Budget: 280 Tokens/Bild als Standard, für OCR und Texterkennung empfehlen sich 560–1120 Tokens pro Bild.  
>  · vLLM unterstützt neben NVIDIA CUDA auch AMD ROCm (MI300X/MI325X/MI350X/MI355X), Google Cloud TPUs und Intel Xeon 6 CPUs.  
>  · Lizenz: Apache 2.0 für alle Gemma-4-Modelle inkl. EmbeddingGemma 2. Frühere Gemma-Generationen standen unter den eigenen Gemma Terms of Use.  
>  · Stand Dezember 2026: kein Gemma 4.x oder Gemma 5 angekündigt. MedGemma 2 (03.12.2026) ist der erste Ableger auf Gemma-4-Basis, als 26B-MoE (4B aktiv) und E4B, mit eigener Health-Lizenz (HAI-DEF) statt Apache 2.0. ShieldGemma, FunctionGemma, T5Gemma, TranslateGemma und VaultGemma basieren weiterhin auf Gemma 3.
