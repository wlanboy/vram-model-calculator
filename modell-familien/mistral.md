# Mistral & Mixtral

*Mistral AI · Dense, MoE, Vision & Reasoning · seit September 2023 · Stand Dezember 2026*

**Merkmale:** mistral3 / mistral4 · MoE (Small 4, Large 3/4, Mistral 5) · Function Calling · Agentic Coding · MLA (MoE-Modelle) · Vision · Thinking / Reasoning

## Architektur & Parameter

### Ministral 3 3B (Dense, Vision)

- **Parameter:** 3,8 B (inkl. 0,4 B Vision)
- **Layer:** 26
- **Attention Heads:** 32 (GQA: 8 KV-Heads)
- **Kontextfenster:** 256k Token
- **Tokenizer:** Tekken (131k Vokabular)
- **Varianten:** Base · Instruct · Reasoning
- **Veröffentlicht:** 2. Dezember 2025
- **Lizenz:** Apache 2.0

### Ministral 3 8B (Dense, Vision)

- **Parameter:** 8,9 B (inkl. Vision)
- **Layer:** 34
- **Attention Heads:** 32 (GQA: 8 KV-Heads)
- **Kontextfenster:** 256k Token
- **Tokenizer:** Tekken (131k Vokabular)
- **Varianten:** Base · Instruct · Reasoning
- **Veröffentlicht:** 2. Dezember 2025
- **Lizenz:** Apache 2.0

### Ministral 3 14B (Dense, Thinking, Vision)

- **Parameter:** 13,9 B (inkl. Vision)
- **Layer:** 40
- **Attention Heads:** 32 (GQA: 8 KV-Heads)
- **Kontextfenster:** 256k Token
- **Tokenizer:** Tekken (131k Vokabular)
- **Varianten:** Base · Instruct · Reasoning
- **Veröffentlicht:** 2. Dezember 2025
- **Lizenz:** Apache 2.0

### Mistral Small 3.2 24B (Dense, Vision)

- **Parameter:** 24 B
- **Layer:** 40
- **Attention Heads:** 32 (GQA: 8 KV-Heads)
- **Kontextfenster:** 128k Token
- **Besonderheit:** Letztes dichtes Small-Modell; Nachfolger Small 4 ist MoE
- **Veröffentlicht:** Juni 2025
- **Lizenz:** Apache 2.0

### Devstral Small 2 24B (Dense, Vision)

- **Parameter:** 24 B
- **Layer:** 40
- **Attention Heads:** 32 (GQA: 8 KV-Heads)
- **Kontextfenster:** 256k Token
- **Besonderheit:** Agentic Coding · Tool-Use, für Mistral Vibe CLI
- **Veröffentlicht:** 9. Dezember 2025 (Nachfolger von 2507)
- **Lizenz:** Apache 2.0

### Magistral Small 24B (Dense, Thinking, abgelöst)

- **Parameter:** 24 B
- **Layer:** 40
- **Attention Heads:** 32 (GQA: 8 KV-Heads)
- **Kontextfenster:** 128k Token
- **Besonderheit:** Erstes Mistral-Reasoning-Modell, ab 2509 mit Vision
- **Nachfolger:** Small 4 (Reasoning-Modus), Ministral 3 Reasoning
- **Veröffentlicht:** September 2025 (2509)
- **Lizenz:** Apache 2.0

### Mistral Small 4 119B-A6B (MoE 4/128, Thinking, Vision)

- **Aktive Parameter:** 6,5 B (6 B ohne Embeddings)
- **Parameter gesamt:** 119 B
- **Experten:** 4 aktiv / 128 + 1 Shared
- **Layer:** 36
- **Attention:** MLA, 32 Heads (KV-Rang 256)
- **Kontextfenster:** 256k Token
- **Tokenizer:** Tekken (131k Vokabular)
- **Besonderheit:** Vereint Instruct, Magistral, Pixtral und Devstral; reasoning_effort none/high
- **Zusatz-Checkpoints:** NVFP4 (~71 GB), EAGLE-Draft
- **Veröffentlicht:** 16. März 2026
- **Lizenz:** Apache 2.0

### Mistral Medium 3.5 128B (Dense, Thinking, Vision)

- **Parameter:** 128 B
- **Layer:** 88
- **Attention Heads:** 96 (GQA: 8 KV-Heads)
- **Kontextfenster:** 256k Token
- **Tokenizer:** Tekken (131k Vokabular)
- **Besonderheit:** Instruct + Reasoning + Coding in einem Modell; ersetzt Devstral 2 in Vibe
- **Zusatz-Checkpoint:** EAGLE-Draft (vLLM/SGLang)
- **Veröffentlicht:** Ende April 2026 (26.04)
- **Lizenz:** Modified MIT (max. 20 Mio. USD Monatsumsatz)

### Devstral 2 123B (Dense, abgelöst)

- **Parameter:** 125 B
- **Layer:** 88
- **Attention Heads:** 96 (GQA: 8 KV-Heads)
- **Kontextfenster:** 256k Token
- **Modalitäten:** nur Text
- **Nachfolger:** Mistral Medium 3.5 (gleiche Architektur)
- **Veröffentlicht:** 9. Dezember 2025
- **Lizenz:** Modified MIT (max. 20 Mio. USD Monatsumsatz)

### Mistral Large 3 675B (MoE 4/128, Vision, abgelöst)

- **Aktive Parameter:** 41 B (39 B LM + 2,5 B Vision)
- **Parameter gesamt:** 675 B
- **Experten:** 4 aktiv / 128 + 1 Shared
- **Layer:** 61
- **Attention:** MLA, 128 Heads (KV-Rang 512)
- **Kontextfenster:** 256k Token
- **Nachfolger:** Mistral Large 4
- **Veröffentlicht:** 2. Dezember 2025
- **Lizenz:** Apache 2.0

### Mistral Large 4 1T-A52B (MoE 4/128, Thinking, Vision)

- **Aktive Parameter:** 49 B (52 B inkl. Embeddings)
- **Parameter gesamt:** ~1 T
- **Experten:** 4 aktiv / 128 + 1 Shared
- **Layer:** 72
- **Attention:** MLA (KV-Rang 512) + Sparse Attention, 64 Heads
- **Kontextfenster:** 1M Token
- **Vokabular:** 204.800 (neuer Tokenizer)
- **Besonderheit:** reasoning_effort low/medium/high, DSpark-Draft-Head eingebaut
- **Veröffentlicht:** 29. Oktober 2026 (API-Preview 6. Oktober)
- **Lizenz:** Mistral Ecosystem Open-Weight (Modified MIT)

### Mistral 5 Nano 95B-A7B (NemoChonk) (MoE 10/512, Thinking, Vision, Preview)

- **Aktive Parameter:** 6,7 B
- **Parameter gesamt:** 95,2 B
- **Experten:** 10 aktiv / 512 + 1 Shared (Shortcut-MoE)
- **Layer:** 72
- **Attention:** GDP-Linear-Attention-Hybrid, Sparse-Attention-Kernels
- **Kontextfenster:** 1M Token
- **Vokabular:** ~262k, ~50 Sprachen
- **Besonderheit:** Multi-Token-Prediction (3 Token, Speculative Decoding); reasoning_effort low/high/max; Original-Checkpoint MXFP4 (1× H100)
- **Veröffentlicht:** 17. Dezember 2026 (Preview, gemeinsam mit NVIDIA vortrainiert)
- **Lizenz:** Mistral 5 Ecosystem Open-Weight (Modified MIT)

### Mistral 5 Flash 422B-A24B (NemoChonk) (MoE 10/512, Thinking, Vision, Preview)

- **Aktive Parameter:** 24,1 B
- **Parameter gesamt:** 422,1 B
- **Experten:** 10 aktiv / 512 + 1 Shared (Shortcut-MoE)
- **Layer:** 92
- **Attention:** GDP-Linear-Attention-Hybrid, Sparse-Attention-Kernels
- **Kontextfenster:** 1M Token
- **Vokabular:** ~262k, ~50 Sprachen
- **Besonderheit:** Multi-Token-Prediction; reasoning_effort low/high/max; mit Muon in MXFP8 trainiert; 8× H100, 4× H200 oder 2× B200
- **Veröffentlicht:** 17. Dezember 2026 (Preview, gemeinsam mit NVIDIA vortrainiert)
- **Lizenz:** Mistral 5 Ecosystem Open-Weight (Modified MIT)

### Ältere Modelle (2023–2024) (abgelöst)

- **Mistral 7B v0.3:** 7,2 B · 32 Layer · 32k · Apache 2.0 → Ministral 3 8B
- **Mistral Nemo 12B:** 12 B · 40 Layer · 128k · Apache 2.0 · Basis vieler Finetunes
- **Pixtral 12B:** 12 B + 0,4 B Vision · 128k · Apache 2.0 → Ministral 3 14B
- **Codestral 22B:** 22 B · 56 Layer · 32k · FIM · MNPL → Devstral Small 2
- **Mixtral 8x7B:** 46,7 B / 12,9 B aktiv · 32k · Apache 2.0 → Small 4
- **Mixtral 8x22B:** 141 B / 39 B aktiv · 64k · Apache 2.0 → Small 4
- **Mistral Large 2:** 123 B · 128k · Research License → Large 3/4

## VRAM-Kompatibilität (Q4-Quantisierung)

| Modell | Typ | VRAM Q4 | 6 GB VRAM (z. B. NVIDIA A2000) | 12 GB VRAM (z. B. RTX 3060 Ti) | 16 GB VRAM (z. B. RTX 4060 Ti) | 24 GB VRAM (z. B. Intel Arc Pro B60) | CPU · 16 GB RAM (z. B. Ryzen 7 (AM4)) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ministral 3 3B | Dense Vision | ~2 GB<br>(+0,8 GB mmproj) | **Perfekt**: Läuft voll im VRAM, Puffer für Kontext und Bilder | **Ultra-komfortabel**: Massig Platz, viele parallele Anfragen | **Ultra-komfortabel**: Viel Reserve für lange 256k-Kontexte | **Ultra-Leicht**: Ideal für Edge/Batch-Betrieb | **Gut nutzbar**: ~18–22 Tok/Sek · passt locker in RAM |
| Ministral 3 8B | Dense Vision | ~5,2 GB<br>(+0,9 GB mmproj) | **Grenzbereich**: Nur Text, kurzer Kontext; mmproj passt kaum noch dazu | **Komfortabel**: Text + Vision mit 32k Kontext | **Sehr komfortabel**: Puffer für lange Kontexte und Reasoning | **Ultra-komfortabel**: Platz für 128k Kontext | **Gut nutzbar**: ~10–12 Tok/Sek (Schätzung) · passt komplett in RAM |
| Ministral 3 14B (Instruct / Reasoning) | Dense Thinking | ~7,7–8,2 GB<br>(+0,8 GB mmproj) | **Nicht möglich**: VRAM zu klein; Modell überschreitet Limit | **Grenzbereich**: Passt knapp; lange Thinking-Ketten brauchen KV-Cache-Puffer | **Komfortabel**: Ausreichend Puffer für Reasoning-Ketten | **Sehr komfortabel**: Viel Puffer für lange Chain-of-Thought | **Akzeptabel**: ~7–9 Tok/Sek · Thinking-Ketten verlängern Antwortzeit spürbar |
| Mistral 7B v0.3 abgelöst | Dense | ~4 GB | **Perfekt**: Läuft voll im VRAM, ~2 GB Puffer für Kontext | **Sehr komfortabel**: Massig Platz für den 32k-Kontext | **Ultra-komfortabel**: Viel Reserven für parallele Anfragen | **Ultra-Leicht**: Ministral 3 8B ist bei gleichem Platz die bessere Wahl | **Gut nutzbar**: ~12–15 Tok/Sek · Modell passt komplett in RAM |
| Mistral Nemo 12B | Dense | ~7,5 GB | **Nicht möglich**: VRAM zu klein; Modell überschreitet Limit | **Grenzbereich**: Passt knapp; kaum Puffer für langen 128k-Kontext | **Komfortabel**: Ausreichend Puffer für normalen Kontext | **Sehr komfortabel**: Riesiger KV-Cache-Puffer verfügbar | **Akzeptabel**: ~8–10 Tok/Sek · Belegt halben RAM; bei 128k-Kontext träge |
| Codestral 22B abgelöst | Dense | ~11,8 GB | **Nicht möglich**: VRAM viel zu klein | **Grenzbereich**: Passt gerade so; kaum Puffer für langen Code-Kontext | **Knapp (Limit)**: Modell passt, aber bei großen Dateien droht Überlauf | **Komfortabel**: Guter Puffer für Code-Completion und FIM | **Grenzbereich**: ~5–6 Tok/Sek · nahe am 16-GB-RAM-Limit |
| Mistral Small 3.2 24B | Dense Vision | ~14 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM zu klein | **Grenzbereich**: Passt knapp; kaum Puffer für Kontext oder Bilder | **Komfortabel**: Guter Puffer für Text + Vision-Prompts | **Grenzbereich**: ~5–7 Tok/Sek · Modell + Kontext nahe an 16-GB-RAM-Limit |
| Devstral Small 2 24B | Dense Vision | ~13,4 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM zu klein | **Grenzbereich**: Passt knapp; agentische Tool-Loops brauchen Kontext-Puffer | **Komfortabel**: Guter Puffer für lange Agenten-Sessions | **Grenzbereich**: ~5–7 Tok/Sek · nahe an 16-GB-RAM-Limit |
| Magistral Small 24B abgelöst | Dense Thinking | ~13,3 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM zu klein | **Grenzbereich**: Passt knapp; lange Denk-Ketten benötigen KV-Cache-Puffer | **Komfortabel**: Guter Puffer für ausgedehnte Reasoning-Ketten | **Nicht möglich**: Reasoning-Ketten verlangsamen CPU-Betrieb zusätzlich stark |
| Mixtral 8x7B (46,7 B) abgelöst | MoE 2/8 | ~29 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: Alle 8 Experten brauchen gemeinsam ~29 GB | **Nur Q2_K (~18 GB)**: Starker Qualitätsverlust; kaum praxistauglich | **Q3_K_M (~23 GB)**: Passt knapp; minimaler Kontext-Puffer | **Nicht möglich**: Sprengt 16 GB RAM; System swappt massiv |
| Mistral Small 4 (119 B, 6,5 B aktiv) | MoE 4/128 | ~72,6 GB | **Nicht möglich**: VRAM viel zu klein | **Nur mit Experten-Offload**: Experten im System-RAM (≥ 64 GB für Q3_K_M); nur sinnvoll mit schnellem DDR5 | **Nur mit Experten-Offload**: Attention + Shared Expert im VRAM, Rest im RAM · ~8–12 Tok/Sek (Schätzung) | **Nur mit Experten-Offload**: Mehr Experten-Layer im VRAM; ≥ 64 GB RAM nötig · ~10–15 Tok/Sek (Schätzung) | **Nicht möglich**: Selbst IQ2_XXS (~34 GB) sprengt 16 GB RAM |
| Mistral Medium 3.5 (128 B) / Devstral 2 (123 B) | Dense | ~75–78 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: Dichtes Modell; Offload bringt <2 Tok/Sek. Ab 4× 24 GB GPU | **Nicht möglich**: Sprengt jeden Consumer-RAM |
| Mistral Large 3 (675 B) abgelöst | MoE 4/128 | ~407 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: Selbst UD-TQ1_0 braucht ~169 GB | **Nicht möglich**: Nur Datacenter oder Workstation mit ≥ 256 GB RAM |
| Mistral Large 4 (~1 T, 52 B aktiv) | MoE 4/128 | ~635 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: Selbst UD-IQ1_S braucht ~233 GB | **Nicht möglich**: Nur Datacenter (8× H200/B200) oder Server mit ≥ 384 GB RAM |
| Mistral 5 Nano (95 B, 6,7 B aktiv) | MoE 10/512 | ~53,4 GB<br>(+1,8 GB mmproj) | **Nicht möglich**: VRAM viel zu klein | **Nur mit Experten-Offload**: Experten im System-RAM (≥ 64 GB); nur sinnvoll mit schnellem DDR5 | **Nur mit Experten-Offload**: Attention + Shared Expert im VRAM, Rest im RAM · ~8–12 Tok/Sek (Schätzung) | **Nur mit Experten-Offload**: Mehr Experten-Layer im VRAM; ≥ 32 GB RAM bei Q2_K (44 GB) bzw. ≥ 64 GB bei MXFP4 | **Nicht möglich**: Selbst UD-IQ2_XXS (~26,8 GB) sprengt 16 GB RAM |
| Mistral 5 Flash (422 B, 24 B aktiv) | MoE 10/512 | ~233 GB<br>(+1,9 GB mmproj) | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: Selbst Q2_K braucht ~192 GB | **Nicht möglich**: Nur Datacenter (8× H100, 4× H200) oder Server mit ≥ 256 GB RAM |

## Fähigkeiten & Modalitäten

| Modell | Text | Code | Vision | Thinking | Function Calling | Multilingual | Kontext | Lizenz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ministral 3 3B / 8B | ✅ | ◐ (generalistisch, kein Spezialist) | ✅ | ◐ (eigene Reasoning-Variante) | ✅ | ✅ | 256k | Apache 2.0 |
| Ministral 3 14B | ✅ | ✅ | ✅ | ✅ (Reasoning-Variante) | ✅ | ✅ | 256k | Apache 2.0 |
| Mistral 7B v0.3 | ✅ | ◐ (generalistisch, kein Spezialist) | ❌ | ❌ | ◐ (ab v0.3) | ◐ (primär Englisch) | 32k | Apache 2.0 |
| Mistral Nemo 12B | ✅ | ✅ | ❌ | ❌ | ✅ | ✅ | 128k | Apache 2.0 |
| Codestral 22B | ◐ (sekundär, Text-Fokus gering) | ✅ | ❌ | ❌ | ❌ | ◐ (80+ Programmiersprachen, kein allg. Multilingual) | 32k | MNPL |
| Mistral Small 3.2 24B | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | 128k | Apache 2.0 |
| Devstral Small 2 24B | ✅ | ✅ | ✅ | ❌ | ✅ (Tool-Use/Agenten-Loops) | ◐ | 256k | Apache 2.0 |
| Magistral Small 24B | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 128k | Apache 2.0 |
| Mixtral 8x7B / 8x22B | ✅ | ✅ | ❌ | ❌ | ✅ | ✅ | 32k / 64k | Apache 2.0 |
| Mistral Small 4 119B | ✅ | ✅ (enthält Devstral-Fähigkeiten) | ✅ | ✅ (reasoning_effort none/high) | ✅ | ✅ | 256k | Apache 2.0 |
| Mistral Medium 3.5 128B | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 256k | Modified MIT |
| Devstral 2 123B | ✅ | ✅ | ❌ | ❌ | ✅ (Tool-Use/Agenten-Loops) | ◐ | 256k | Modified MIT |
| Mistral Large 3 675B | ✅ | ✅ | ✅ | ❌ (Reasoning-Version angekündigt, nicht offen erschienen) | ✅ | ✅ | 256k | Apache 2.0 |
| Mistral Large 4 1T | ✅ | ✅ | ✅ | ✅ (reasoning_effort low/medium/high) | ✅ | ✅ (160+ Sprachen) | 1M | Ecosystem (Mod. MIT) |
| Mistral 5 Nano 95B | ✅ | ✅ | ✅ | ✅ (reasoning_effort low/high/max) | ✅ | ✅ (~50 Sprachen) | 1M | Ecosystem 5 (Mod. MIT) |
| Mistral 5 Flash 422B | ✅ | ✅ | ✅ | ✅ (reasoning_effort low/high/max) | ✅ | ✅ (~50 Sprachen) | 1M | Ecosystem 5 (Mod. MIT) |

## Quantisierungen

| Modell | Format | Variante | VRAM | Hinweis |
| --- | --- | --- | --- | --- |
| Ministral 3 3B | GGUF | Q4_K_M | ~2,0 GB | + 0,8 GB mmproj; läuft auch auf Edge-Geräten |
| Ministral 3 3B | GGUF | Q6_K | ~2,6 GB | Bessere Qualität für 6-GB-GPUs |
| Ministral 3 8B | GGUF | Q4_K_M | ~5,2 GB | + 0,9 GB mmproj; empfohlen für 8–12-GB-GPUs |
| Ministral 3 8B | GGUF | Q8_0 | ~9,0 GB |   |
| Ministral 3 14B | GGUF | Q4_K_M | ~7,7–8,2 GB | 7,7 GB offizielles Reasoning-GGUF, 8,2 GB unsloth Instruct; + 0,8 GB mmproj |
| Ministral 3 14B | GGUF | Q8_0 | ~14,4 GB | Für 16–24-GB-GPUs |
| Mistral 7B v0.3 | GGUF | Q4_K_M | ~4,1 GB | Empfohlen für 6-GB-GPUs |
| Nemo 12B | GGUF | Q4_K_M | ~7,5 GB | Q4_K_S ~6,6 GB; offizielles FP8 (QAT) ~12 GB für Hopper |
| Codestral 22B | GGUF | Q4_K_M | ~11,8 GB | Nur nicht-produktive Nutzung (MNPL) |
| Mistral Small 3.2 24B | GGUF | Q4_K_M | ~14 GB | Empfohlen für 16–24-GB-GPUs |
| Devstral Small 2 24B | GGUF | Q4_K_M | ~13,4 GB | + 0,8 GB mmproj; empfohlen für 16–24-GB-GPUs |
| Magistral Small 24B | GGUF | Q4_K_M | ~13,3 GB | + 0,8 GB mmproj |
| 24B-Modelle allgemein | FP16 | — | ~48 GB | Volles Gewicht (Small 3.2, Devstral Small 2, Magistral) |
| Mixtral 8x7B | GGUF | Q3_K_M | ~23 GB | Q2_K ~18 GB, Q4_K_M ~29 GB |
| Mistral Small 4 119B | GGUF | UD-IQ2_XXS | ~34,9 GB | Kleinste brauchbare Stufe (unsloth); 24 GB VRAM + 32 GB RAM |
| Mistral Small 4 119B | GGUF | Q3_K_M | ~54,6 GB | 24 GB VRAM + 64 GB RAM mit Experten-Offload |
| Mistral Small 4 119B | GGUF | Q4_K_M | ~72,6 GB | MXFP4_MOE ~71,8 GB; + 0,9 GB mmproj; 96-GB-Mac oder 128 GB Unified Memory |
| Mistral Small 4 119B | GGUF | Q8_0 | ~126,5 GB |   |
| Mistral Small 4 119B | NVFP4 (offiziell) | — | ~71 GB | Für vLLM/SGLang auf Blackwell; Original-Checkpoint FP8 ~121 GB |
| Mistral Medium 3.5 128B | GGUF | Q3_K_M | ~61–63 GB | unsloth 60,6 GB, bartowski 63,3 GB |
| Mistral Medium 3.5 128B | GGUF | Q4_K_M | ~75–78 GB | + 5,4 GB mmproj; 4× 24 GB GPU oder 128-GB-Mac |
| Mistral Medium 3.5 128B | GGUF | Q8_0 | ~132,9 GB | Original-Checkpoint FP8 ~128 GB |
| Devstral 2 123B | GGUF | Q4_K_M | ~74,9 GB | Kein mmproj (nur Text); Q8_0 ~132,9 GB |
| Mistral Large 3 675B | GGUF | UD-Q2_K_XL | ~256 GB | UD-TQ1_0 ~169 GB; + 5,1 GB mmproj |
| Mistral Large 3 675B | GGUF | Q4_K_M | ~407 GB | Nur Server mit ≥ 512 GB RAM oder Multi-GPU-Node |
| Mistral Large 4 1T | GGUF | UD-IQ1_S | ~233 GB | UD-Q2_K_XL ~378 GB; + 3,4 GB mmproj |
| Mistral Large 4 1T | GGUF | Q4_K_M | ~635 GB | ggml-org; Q8_0 ~1.115 GB, BF16 ~2.099 GB |
| Mistral 5 Nano 95B | GGUF | UD-IQ2_XXS | ~26,8 GB | unsloth; kleinste Stufe, UD-Q2_K_XL ~38,3 GB, UD-IQ3_XXS ~41,4 GB |
| Mistral 5 Nano 95B | GGUF | Q2_K | ~44,2 GB | ggml-org; + 1,8 GB mmproj; MTP-Draft ~3,5 GB separat |
| Mistral 5 Nano 95B | GGUF | MXFP4 | ~53,4 GB | ggml-org, entspricht dem Original-Checkpoint; unsloth UD-Q3_K_XL ~49,9 GB |
| Mistral 5 Flash 422B | GGUF | Q2_K | ~192 GB | ggml-org, 3 Dateien; + 1,9 GB mmproj |
| Mistral 5 Flash 422B | GGUF | MXFP4 | ~233 GB | ggml-org, 3 Dateien; MTP-Draft ~9,4 GB separat |

## KV-Cache nach Kontextlänge (f16, zusätzlich zu den Gewichten)

| Kontextlänge | Ministral 3 3B | Ministral 3 8B | Ministral 3 14B · Small 3.2 · Devstral Small 2 | Small 4 (MLA) | Medium 3.5 · Devstral 2 |
| --- | --- | --- | --- | --- | --- |
| 8 K Token | ~0,9 GB | ~1,1 GB | ~1,3 GB | ~0,2 GB | ~3,0 GB |
| 32 K Token | ~3,5 GB | ~4,6 GB | ~5,4 GB | ~0,8 GB | ~11,8 GB |
| 128 K Token | ~14,0 GB | ~18,3 GB | ~21,5 GB | ~3,0 GB | ~47,2 GB |
| 256 K Token | ~27,9 GB | ~36,5 GB | ~43,0 GB | ~6,0 GB | ~94,5 GB |

## Deployment

### Einfachste Option (Ollama)

- **Ministral 3:** ollama run ministral-3:8b
- **Mistral Small:** ollama run mistral-small3.2
- **Devstral Small 2:** ollama run devstral-small-2
- **Magistral:** ollama run magistral
- **Medium 3.5:** ollama run mistral-medium-3.5
- **Devstral 2:** ollama run devstral-2
- **Nemo 12B:** ollama run mistral-nemo
- **Small 4:** kein offizielles Ollama-Modell, GGUF über llama.cpp

### GUI mit GGUF-Auswahl (LM Studio)

- **Alle Modelle:** GGUF direkt wählbar
- **Vision-Modelle:** mmproj-Datei zusätzlich laden
- **Small 4 Tipp:** Experten auf CPU auslagern, Attention auf GPU

### KV- und MoE-Optimierung (llama.cpp)

- **KV-Quantisierung:** --cache-type-k q8_0 --cache-type-v q8_0
- **GPU-Offload:** -ngl 999
- **MoE-Experten in RAM:** --n-cpu-moe 36
- **Vision-Modelle:** --mmproj mmproj-F16.gguf
- **Support:** Small 4 (mistral4) seit 16.03.2026, Large 4 seit 29.10.2026, Mistral 5 seit 17.12.2026
- **GGUF-Quelle:** mistralai, unsloth, bartowski, ggml-org

### Single-GPU (bis 24B) (vLLM)

- **Ministral 3 14B:** vllm serve mistralai/Ministral-3-14B-Instruct-2512
- **Small 3.2:** vllm serve mistralai/Mistral-Small-3.2-24B-Instruct-2506
- **Devstral Small 2:** vllm serve mistralai/Devstral-Small-2-24B-Instruct-2512

### Multi-GPU (Small 4 / Medium / Large / Mistral 5) (vLLM)

- **Small 4 (FP8):** min. 4× H100 oder 2× H200
- **Medium 3.5:** ab 4 GPUs (laut Mistral)
- **Large 4:** --tensor-parallel-size 8
- **Mistral 5 Nano:** 1× H100 (MXFP4) oder 1× H200 (FP8)
- **Mistral 5 Flash:** 8× H100, 4× H200 oder 2× B200; Mistral-vLLM-Fork nötig
- **Parser:** --tool-call-parser mistral --reasoning-parser mistral
- **GPU-Auslastung:** --gpu-memory-utilization 0.90

> **Hinweise:**  
>  · VRAM-Werte gelten für Q4_K_M-Quantisierung *ohne* KV-Cache. Die GGUF-Größen stammen aus den Repos von mistralai, unsloth, bartowski und ggml-org sowie aus lokal gescannten Dateien. Bei vollem Kontextfenster steigt der Bedarf deutlich, siehe KV-Cache-Tabelle.  
>  · Die KV-Cache-Werte sind aus der config.json berechnet (Layer × KV-Heads × Head-Dim, f16). Mit `q8_0` halbiert sich der Bedarf ungefähr. Small 4, Large 3 und Large 4 nutzen Multi-Head Latent Attention (MLA) und speichern pro Token nur einen komprimierten Vektor. Deshalb braucht Small 4 bei 256k Kontext nur etwa 6 GB KV-Cache, Medium 3.5 dagegen rund 95 GB.  
>  · Bei MoE-Modellen müssen alle Experten im Speicher liegen. Der Bedarf richtet sich nach der Gesamtparameterzahl, nicht nach den aktiven Parametern. Bei Small 4 sind pro Token nur 6,5 B Parameter aktiv. Deshalb lohnt sich der Experten-Offload in den System-RAM (`--n-cpu-moe`). Die Geschwindigkeit hängt dann vor allem von der RAM-Bandbreite ab, die Tok/Sek-Angaben in der Tabelle sind Schätzungen.  
>  · Ministral 3 (3B, 8B, 14B) steht unter Apache 2.0, nicht unter der Mistral Research License. Jede Größe gibt es als Base, Instruct und Reasoning, alle mit Vision-Encoder.  
>  · Mistral Small 4 (März 2026) vereint Mistral Small, Magistral (Reasoning), Pixtral (Vision) und Devstral (Agentic Coding) in einem MoE-Modell. Für 16–24-GB-GPUs ohne viel System-RAM bleiben Mistral Small 3.2, Devstral Small 2 und Ministral 3 14B die passenden dichten Modelle.  
>  · Mistral Medium 3.5 und Devstral 2 stehen unter einer Modified-MIT-Lizenz. Firmen mit mehr als 20 Mio. USD Monatsumsatz (inkl. Arbeitgeber) brauchen eine kommerzielle Lizenz von Mistral. Mistral führt Medium 3.5 in der API seit 31.10.2026 als veraltet, Nachfolger dort ist Large 4. Die offenen Gewichte bleiben verfügbar.  
>  · Medium 3.5: Die ursprüngliche Transformers-Config hatte einen Fehler, der die Qualität bei langem Kontext verschlechtert. GGUFs, die vor der Korrektur erstellt wurden, sind ebenfalls betroffen. Wer ein GGUF lädt, sollte prüfen, ob es nach der Korrektur erstellt wurde.  
>  · Mistral Large 4 (Oktober 2026) steht unter der Mistral Ecosystem Open-Weight License, einer modifizierten MIT-Lizenz. Kommerzielle Nutzung ist erlaubt, wer das Modell als Model-as-a-Service anbietet, braucht eine separate Lizenz. Mistral Large 3 (Dezember 2025) bleibt unter Apache 2.0.  
>  · Codestral 22B steht unter der Mistral AI Non-Production License (MNPL). Für lokales agentisches Coding ist Devstral Small 2 (Apache 2.0) der Nachfolger, Codestral bleibt nur für Fill-in-Middle in IDEs interessant.  
>  · Mistral Nemo 12B ist veraltet, dient aber weiterhin als Basis vieler Community-Finetunes (z. B. Rollenspiel-Modelle).  
>  · Mistral 5 (Nano und Flash, 17.12.2026) ist als Preview erschienen, gemeinsam mit NVIDIA vortrainiert (Nemotron Coalition), Nachtraining durch Mistral. Beide Modelle haben 512 Experten mit Top-10-Routing und ein Attention-Hybrid mit linearer Attention. Die KV-Cache-Werte stehen deshalb nicht in der KV-Cache-Tabelle, weil sich der Cache der Hybrid-Architektur nicht aus der Standard-Formel berechnen lässt und keine Messwerte vorliegen. Die Hybrid-Architektur hält den Cache bei 1M Kontext vermutlich deutlich kleiner als bei reinen GQA-Modellen, gemessen ist das aber nicht.  
>  · Mistral 5: Die VRAM-Werte beziehen sich auf MXFP4, weil es für beide Modelle kein offizielles Q4_K_M gibt. Die Lizenz (Mistral 5 Ecosystem Open-Weight) ist eine modifizierte MIT-Lizenz. Organisationen mit mehr als 1 Mrd. USD Jahresumsatz und Anbieter von Model-as-a-Service brauchen eine separate Vereinbarung. Aktuelle Quellen sind die Model-Cards auf Hugging Face und die ggml-org-/unsloth-GGUF-Repos.  
>  · Weitere offene Mistral-Modelle aus 2026 sind Spezialmodelle und fehlen in der VRAM-Tabelle: Voxtral Mini 4B Realtime (Spracherkennung, Apache 2.0), Voxtral 4B TTS (Sprachausgabe, CC BY-NC 4.0), Leanstral 1.5 119B-A6B (Lean-4-Beweise, Basis Small 4), Shieldstral 3B (Moderation), die Timestral-Zeitreihenmodelle und Mistral Multimodal Embed 1B (Embeddings für Text, Bild und Video, 1,24 B Parameter, Dimension 1.024, Apache 2.0, November 2026).
