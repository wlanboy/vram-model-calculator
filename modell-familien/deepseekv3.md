# DeepSeek V3 & V4 (inkl. R1)

*DeepSeek AI · MoE (V3: 8/256 · V4: 6/256–384) & Dense Distilled · 128k–1M Kontext · 129k Vokabular · MIT-Lizenz · Stand Dezember 2026*

**Merkmale:** MoE 8/256 · MoE 6/384 · Distilled Dense · Thinking / Reasoning · Function Calling · MLA / DSA / CSA+HCA · 1M Kontext (V4) · Vision (V4.1) · Enterprise / API

## Architektur & Parameter — V4 / V4.1 (2026)

### DeepSeek V4-Flash (Preview) (MoE 6/256)

- **Aktive Parameter:** 13 B
- **Parameter gesamt:** 284 B
- **Experten:** 6 aktiv / 256 + 1 shared
- **Layer:** 43 (+1 MTP)
- **Hidden Dim:** 4.096
- **Kontextfenster:** 1M Token
- **Vokabular:** 129.280
- **Attention:** Hybrid CSA + HCA, SWA 128
- **Gewichte:** Experten FP4, Rest FP8
- **Veröffentlicht:** 24. Apr. 2026
- **Lizenz:** MIT

### DeepSeek V4-Flash-0731 (MoE 6/256)

- **Aktive Parameter:** 13 B
- **Parameter gesamt:** 284 B (+ DSpark-Modul)
- **Experten:** 6 aktiv / 256 + 1 shared
- **Layer:** 43
- **Kontextfenster:** 1M Token
- **Attention:** Hybrid CSA + HCA, SWA 128
- **Reasoning:** low / high / max
- **Besonderheit:** Finale Version, löst Preview ab; DSpark-Spekulativ-Decoding
- **Veröffentlicht:** 31. Juli 2026
- **Lizenz:** MIT

### DeepSeek V4-Pro (Preview) (MoE 6/384)

- **Aktive Parameter:** 49 B
- **Parameter gesamt:** 1,6 T
- **Experten:** 6 aktiv / 384 + 1 shared
- **Layer:** 61 (+1 MTP)
- **Hidden Dim:** 7.168
- **Kontextfenster:** 1M Token
- **Vokabular:** 129.280
- **Attention:** Hybrid CSA + HCA, SWA 128
- **Gewichte:** Experten FP4, Rest FP8
- **Veröffentlicht:** 24. Apr. 2026
- **Lizenz:** MIT

### DeepSeek V4-Pro-0813 (MoE 6/384)

- **Aktive Parameter:** 49 B
- **Parameter gesamt:** 1,6 T (+ DSpark-Modul)
- **Experten:** 6 aktiv / 384 + 1 shared
- **Layer:** 61
- **Kontextfenster:** 1M Token
- **Attention:** Hybrid CSA + HCA, SWA 128
- **Reasoning:** low / high / max
- **Besonderheit:** Finale Version (GA), löst Preview ab; DSpark
- **Veröffentlicht:** 13. Aug. 2026
- **Lizenz:** MIT

### DeepSeek V4.1-Flash / -1017 / -1214 (MoE 6/384)

- **Aktive Parameter:** 8 B (Prefill) / 16 B (Decode)
- **Parameter gesamt:** 552 B Backbone + 196 B Engram
- **Experten:** 6 aktiv / 384 + 1 shared
- **Layer:** 40 (20 Encoder + 20 Decoder)
- **Hidden Dim:** 5.120
- **Kontextfenster:** 1M Token
- **Vokabular:** 129.280
- **Attention:** CSA2, FP4-KV (~890 Byte/Token)
- **Besonderheit:** Nativ multimodal (Bild + Text); Reasoning-Effort 1–100; 1214: paralleles Tool Calling
- **Veröffentlicht:** 10. Sep. 2026 · Update 1017: 17. Okt. 2026 · Update 1214: 14. Dez. 2026
- **Lizenz:** MIT

## Architektur & Parameter — V3 / R1 (671 B)

### DeepSeek V3 (MoE 8/256)

- **Aktive Parameter:** 37 B
- **Parameter gesamt:** 671 B
- **Experten:** 8 aktiv / 256 + 1 shared
- **Layer:** 61
- **Hidden Dim:** 7.168
- **Kontextfenster:** 128k Token
- **Vokabular:** 129.280
- **Attention:** MLA (Multi-head Latent)
- **Veröffentlicht:** Dez. 2024
- **Lizenz:** MIT

### DeepSeek V3 0324 (MoE 8/256)

- **Aktive Parameter:** 37 B
- **Parameter gesamt:** 671 B
- **Experten:** 8 aktiv / 256 + 1 shared
- **Layer:** 61
- **Hidden Dim:** 7.168
- **Kontextfenster:** 128k Token
- **Vokabular:** 129.280
- **Attention:** MLA (Multi-head Latent)
- **Veröffentlicht:** März 2025 (Update)
- **Besonderheit:** Stärker bei Coding & Mathe

### DeepSeek V3.1 (MoE 8/256)

- **Aktive Parameter:** 37 B
- **Parameter gesamt:** 671 B
- **Experten:** 8 aktiv / 256 + 1 shared
- **Layer:** 61
- **Kontextfenster:** 128k Token
- **Vokabular:** 129.280
- **Attention:** MLA (Multi-head Latent)
- **Besonderheit:** Hybrid: Thinking + Non-Thinking
- **Veröffentlicht:** Aug. 2025

### DeepSeek V3.1-Terminus (MoE 8/256)

- **Aktive Parameter:** 37 B
- **Parameter gesamt:** 671 B
- **Experten:** 8 aktiv / 256 + 1 shared
- **Layer:** 61
- **Kontextfenster:** 128k Token
- **Attention:** MLA (Multi-head Latent)
- **Besonderheit:** Bugfix-Update von V3.1: weniger Sprachmix, bessere Code-/Search-Agenten
- **Veröffentlicht:** Sep. 2025
- **Lizenz:** MIT

### DeepSeek V3.2-Exp (MoE 8/256)

- **Aktive Parameter:** 37 B
- **Parameter gesamt:** 671 B
- **Experten:** 8 aktiv / 256 + 1 shared
- **Layer:** 61
- **Hidden Dim:** 7.168
- **Kontextfenster:** 160k Token
- **Vokabular:** 129.280
- **Attention:** DSA (DeepSeek Sparse Attention)
- **Besonderheit:** Baut auf V3.1-Terminus; günstigere Long-Context-Inferenz
- **Veröffentlicht:** Sep. 2025

### DeepSeek V3.2 / V3.2-Speciale (MoE 8/256)

- **Aktive Parameter:** 37 B
- **Parameter gesamt:** 671 B
- **Experten:** 8 aktiv / 256 + 1 shared
- **Layer:** 61
- **Kontextfenster:** 160k Token
- **Attention:** DSA (DeepSeek Sparse Attention)
- **Besonderheit:** Finale V3.2; Thinking mit Tool-Nutzung. Speciale: nur Reasoning, kein Tool Calling
- **Veröffentlicht:** Dez. 2025
- **Lizenz:** MIT

### DeepSeek R1 (MoE 8/256)

- **Aktive Parameter:** 37 B
- **Parameter gesamt:** 671 B
- **Experten:** 8 aktiv / 256 + 1 shared
- **Layer:** 61
- **Hidden Dim:** 7.168
- **Kontextfenster:** 128k Token
- **Vokabular:** 129.280
- **Attention:** MLA (Multi-head Latent)
- **Besonderheit:** Reines Reasoning-Modell (GRPO-RL)
- **Veröffentlicht:** Jan. 2025
- **Lizenz:** MIT

### DeepSeek R1-0528 (MoE 8/256)

- **Aktive Parameter:** 37 B
- **Parameter gesamt:** 671 B
- **Experten:** 8 aktiv / 256 + 1 shared
- **Layer:** 61
- **Hidden Dim:** 7.168
- **Kontextfenster:** 128k Token
- **Vokabular:** 129.280
- **Attention:** MLA (Multi-head Latent)
- **Besonderheit:** Post-Training-Update von R1; AIME 2025: 70 % → 87,5 %
- **Veröffentlicht:** Mai 2025
- **Lizenz:** MIT

## Architektur & Parameter — Distilled-Modelle (Consumer-tauglich)

### R1-Distill-Qwen-1.5B (Dense · Qwen2.5)

- **Parameter:** 1,5 B
- **Basis:** Qwen2.5-1.5B-Instruct
- **Layer:** 28
- **Kontextfenster:** 128k Token
- **Thinking:** Ja (destilliert von R1)
- **Lizenz:** MIT

### R1-Distill-Qwen-7B (Dense · Qwen2.5)

- **Parameter:** 7 B
- **Basis:** Qwen2.5-7B-Instruct
- **Layer:** 28
- **Kontextfenster:** 128k Token
- **Thinking:** Ja (destilliert von R1)
- **Lizenz:** MIT

### R1-Distill-Llama-8B (Dense · Llama 3.1)

- **Parameter:** 8 B
- **Basis:** Llama-3.1-8B-Instruct
- **Layer:** 32
- **Kontextfenster:** 128k Token
- **Thinking:** Ja (destilliert von R1)
- **Lizenz:** MIT

### R1-0528-Qwen3-8B (Dense · Qwen3)

- **Parameter:** 8 B
- **Basis:** Qwen3-8B-Base
- **Layer:** 36 (8 KV-Heads)
- **Kontextfenster:** 128k Token
- **Thinking:** Ja (destilliert von R1-0528)
- **Veröffentlicht:** Mai 2025
- **Lizenz:** MIT

### R1-Distill-Qwen-14B (Dense · Qwen2.5)

- **Parameter:** 14 B
- **Basis:** Qwen2.5-14B-Instruct
- **Layer:** 40
- **Kontextfenster:** 128k Token
- **Thinking:** Ja (destilliert von R1)
- **Lizenz:** MIT

### R1-Distill-Qwen-32B (Dense · Qwen2.5)

- **Parameter:** 32 B
- **Basis:** Qwen2.5-32B-Instruct
- **Layer:** 64
- **Kontextfenster:** 128k Token
- **Thinking:** Ja (destilliert von R1)
- **Lizenz:** MIT

### R1-Distill-Llama-70B (Dense · Llama 3.3)

- **Parameter:** 70 B
- **Basis:** Llama-3.3-70B-Instruct
- **Layer:** 80
- **Kontextfenster:** 128k Token
- **Thinking:** Ja (destilliert von R1)
- **Lizenz:** MIT

## VRAM-Kompatibilität — Vollmodelle (Q4_K_M, V4: UD-Q4_K_XL)

| Modell | Typ | VRAM Q4 | 6 GB VRAM (z. B. NVIDIA A2000) | 12 GB VRAM (z. B. RTX 3060 Ti) | 16 GB VRAM (z. B. RTX 4060 Ti) | 24 GB VRAM (z. B. Intel Arc Pro B60) | CPU · 16 GB RAM (z. B. Ryzen 7 (AM4)) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4-Flash / -0731 (284 B) | MoE 6/256 | ~155 GB | **Nicht möglich**: ~26× größer als VRAM | **Nicht möglich**: ~13× größer als VRAM | **Nicht möglich**: ~10× größer als VRAM | **Nur mit Experten-Offload**: ~6× größer als VRAM; mit 96–128 GB RAM ab UD-IQ1_S (~83 GB) lauffähig | **Nicht möglich**: Kleinste Quant (UD-IQ1_S) = 83 GB RAM |
| DeepSeek V4.1-Flash-1017 / -1214 (552 B + Engram) | MoE 6/384 | ~500 GB<br>~298 GB ohne Engram | **Nicht möglich**: ~50× größer als VRAM (ohne Engram) | **Nicht möglich**: ~25× größer als VRAM (ohne Engram) | **Nicht möglich**: ~19× größer als VRAM (ohne Engram) | **Nicht möglich**: ~12× größer als VRAM; UD-IQ1_S braucht ~122 GB RAM + VRAM | **Nicht möglich**: Kleinste Quant (UD-IQ1_S) = ~122 GB RAM, Engram auf SSD |
| DeepSeek V4-Pro / -0813 (1,6 T) | MoE 6/384 | ~850 GB | **Nicht möglich**: ~140× größer als VRAM | **Nicht möglich**: ~70× größer als VRAM | **Nicht möglich**: ~53× größer als VRAM | **Nicht möglich**: ~35× größer als VRAM | **Nicht möglich**: Kleinste Quant (Q2_K, Community) = ~574 GB RAM |
| DeepSeek V3 (671 B) | MoE 8/256 | ~400 GB | **Nicht möglich**: ~65× größer als VRAM | **Nicht möglich**: ~33× größer als VRAM | **Nicht möglich**: ~25× größer als VRAM | **Nicht möglich**: ~17× größer als VRAM | **Nicht möglich**: Kleinste Quant (IQ1_S) = 130+ GB RAM |
| DeepSeek V3 0324 (671 B) | MoE 8/256 | ~400 GB | **Nicht möglich**: ~65× größer als VRAM | **Nicht möglich**: ~33× größer als VRAM | **Nicht möglich**: ~25× größer als VRAM | **Nicht möglich**: ~17× größer als VRAM | **Nicht möglich**: Kleinste Quant (IQ1_S) = 130+ GB RAM |
| DeepSeek V3.1 (671 B) | MoE 8/256 | ~400 GB | **Nicht möglich**: ~65× größer als VRAM | **Nicht möglich**: ~33× größer als VRAM | **Nicht möglich**: ~25× größer als VRAM | **Nicht möglich**: ~17× größer als VRAM | **Nicht möglich**: Kleinste Quant (IQ1_S) = 130+ GB RAM |
| DeepSeek V3.1-Terminus (671 B) | MoE 8/256 | ~400 GB | **Nicht möglich**: ~65× größer als VRAM | **Nicht möglich**: ~33× größer als VRAM | **Nicht möglich**: ~25× größer als VRAM | **Nicht möglich**: ~17× größer als VRAM | **Nicht möglich**: Kleinste Quant (IQ1_S) = 130+ GB RAM |
| DeepSeek V3.2-Exp (671 B) | MoE 8/256 | ~400 GB | **Nicht möglich**: ~65× größer als VRAM | **Nicht möglich**: ~33× größer als VRAM | **Nicht möglich**: ~25× größer als VRAM | **Nicht möglich**: ~17× größer als VRAM | **Nicht möglich**: Kleinste Quant (IQ1_S) = 130+ GB RAM |
| DeepSeek V3.2 / V3.2-Speciale (671 B) | MoE 8/256 | ~400 GB | **Nicht möglich**: ~65× größer als VRAM | **Nicht möglich**: ~33× größer als VRAM | **Nicht möglich**: ~25× größer als VRAM | **Nicht möglich**: ~17× größer als VRAM | **Nicht möglich**: Kleinste Quant (IQ1_S) = 130+ GB RAM |
| DeepSeek R1 (671 B) | MoE 8/256 | ~400 GB | **Nicht möglich**: ~65× größer als VRAM | **Nicht möglich**: ~33× größer als VRAM | **Nicht möglich**: ~25× größer als VRAM | **Nicht möglich**: ~17× größer als VRAM | **Nicht möglich**: Kleinste Quant (IQ1_S) = 130+ GB RAM |
| DeepSeek R1-0528 (671 B) | MoE 8/256 | ~400 GB | **Nicht möglich**: ~65× größer als VRAM | **Nicht möglich**: ~33× größer als VRAM | **Nicht möglich**: ~25× größer als VRAM | **Nicht möglich**: ~17× größer als VRAM | **Nicht möglich**: Kleinste Quant (IQ1_S) = 130+ GB RAM |

## VRAM-Kompatibilität — Distilled-Modelle (Q4)

| Modell | Typ | VRAM Q4 | 6 GB VRAM (z. B. NVIDIA A2000) | 12 GB VRAM (z. B. RTX 3060 Ti) | 16 GB VRAM (z. B. RTX 4060 Ti) | 24 GB VRAM (z. B. Intel Arc Pro B60) | CPU · 16 GB RAM (z. B. Ryzen 7 (AM4)) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R1-Distill-Qwen-1.5B | Dense | ~1 GB | **Ultra-Leicht**: Läuft auf nahezu jeder GPU; massig Platz für langen Kontext | **Ultra-Leicht**: Riesiger Puffer für parallele Slots | **Ultra-Leicht**: Riesiger Puffer für parallele Slots | **Ultra-Leicht**: Riesiger Puffer für parallele Slots | **Sehr gut**: ~20–30 Tok/Sek · Passt problemlos in RAM |
| R1-Distill-Qwen-7B | Dense | ~4–5 GB | **Perfekt**: Passt gut; ~1–2 GB Puffer für Reasoning-Kontext | **Sehr komfortabel**: Viel Platz für langen Thinking-Kontext | **Ultra-komfortabel**: Massig Puffer für lange Reasoning-Chains | **Ultra-komfortabel**: Ideal für produktive Nutzung | **Gut nutzbar**: ~12–15 Tok/Sek · Passt komplett in RAM |
| R1-Distill-Llama-8B | Dense | ~5 GB | **Grenzbereich**: Passt knapp; kaum Puffer für langen Thinking-Kontext | **Komfortabel**: Ausreichend Puffer für Reasoning-Chains | **Sehr komfortabel**: Viel Reserven für langen Kontext | **Ultra-komfortabel**: Ideal für produktive Nutzung | **Gut nutzbar**: ~10–13 Tok/Sek · Passt komplett in RAM |
| R1-0528-Qwen3-8B | Dense | ~5 GB | **Grenzbereich**: Passt knapp; nur ~4k Kontext frei (KV-Cache 144 KB/Token) | **Komfortabel**: ~32k Thinking-Kontext passt | **Sehr komfortabel**: ~64k Kontext; mit Q8-KV-Cache bis ~128k | **Ultra-komfortabel**: Ideal für produktive Nutzung | **Gut nutzbar**: ~10–13 Tok/Sek · Passt komplett in RAM |
| R1-Distill-Qwen-14B | Dense | ~9 GB | **Nicht möglich**: VRAM zu klein | **Grenzbereich**: Passt knapp; kaum Puffer für lange Reasoning-Chains | **Komfortabel**: Guter Puffer für Thinking-Kontext | **Sehr komfortabel**: Riesiger Puffer; Sweet-Spot für Reasoning | **Akzeptabel**: ~6–9 Tok/Sek · Belegt halben RAM; träge bei 128k |
| R1-Distill-Qwen-32B | Dense | ~20 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM zu klein | **Knapp (Limit)**: Passt gerade so; kaum Puffer für Reasoning-Kontext | **Grenzbereich**: Passt, aber langer Thinking-Kontext droht Überlauf | **Nicht möglich**: Überschreitet 16 GB RAM; System swappt |
| R1-Distill-Llama-70B | Dense | ~42 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: Benötigt 2× 24 GB GPU oder 48 GB+ Unified RAM | **Nicht möglich**: Sprengt Consumer-RAM; 64 GB+ RAM notwendig |

## Fähigkeiten

| Modell | Text | Code | Thinking | Function Calling | Multilingual | Kontext | Typ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4-Flash / -0731 | ✅ | ✅ | ◐ (Schaltbar: Non-Think / High / Max) | ✅ | ✅ | 1M | Vollmodell |
| DeepSeek V4-Pro / -0813 | ✅ | ✅ | ◐ (Schaltbar: Non-Think / High / Max) | ✅ | ✅ | 1M | Vollmodell |
| DeepSeek V4.1-Flash / -1017 / -1214 | ✅ | ✅ | ◐ (Reasoning-Effort 1–100) | ✅ | ✅ | 1M | Vollmodell · Vision |
| DeepSeek V3 | ✅ | ✅ | ❌ | ✅ | ✅ | 128k | Vollmodell |
| DeepSeek V3 0324 | ✅ | ✅ | ❌ | ✅ | ✅ | 128k | Vollmodell |
| DeepSeek V3.1 | ✅ | ✅ | ◐ (Hybrid: schaltbar) | ✅ | ✅ | 128k | Vollmodell |
| DeepSeek V3.1-Terminus | ✅ | ✅ | ◐ (Hybrid: schaltbar) | ✅ | ✅ | 128k | Vollmodell |
| DeepSeek V3.2-Exp | ✅ | ✅ | ◐ (Hybrid: schaltbar) | ✅ | ✅ | 160k | Vollmodell |
| DeepSeek V3.2 | ✅ | ✅ | ◐ (Hybrid: schaltbar) | ✅ | ✅ | 160k | Vollmodell |
| DeepSeek V3.2-Speciale | ✅ | ✅ | ✅ | ❌ | ✅ | 160k | Vollmodell |
| DeepSeek R1 | ✅ | ✅ | ✅ | ◐ (eingeschränkt) | ✅ | 128k | Vollmodell |
| DeepSeek R1-0528 | ✅ | ✅ | ✅ | ✅ | ✅ | 128k | Vollmodell |
| R1-Distill-Qwen-1.5B | ✅ | ◐ (begrenzt) | ✅ | ❌ | ◐ (primär EN/ZH) | 128k | Distilled |
| R1-Distill-Qwen-7B | ✅ | ✅ | ✅ | ❌ | ✅ | 128k | Distilled |
| R1-Distill-Llama-8B | ✅ | ✅ | ✅ | ❌ | ✅ | 128k | Distilled |
| R1-0528-Qwen3-8B | ✅ | ✅ | ✅ | ❌ | ✅ | 128k | Distilled |
| R1-Distill-Qwen-14B | ✅ | ✅ | ✅ | ❌ | ✅ | 128k | Distilled |
| R1-Distill-Qwen-32B | ✅ | ✅ | ✅ | ❌ | ✅ | 128k | Distilled |
| R1-Distill-Llama-70B | ✅ | ✅ | ✅ | ❌ | ✅ | 128k | Distilled |

## Quantisierungen — V4-Flash-0731 (284 B)

| Format | Variante | VRAM / RAM | Mindest-Hardware | Hinweis |
| --- | --- | --- | --- | --- |
| GGUF · Unsloth Dynamic | UD-IQ1_S | ~83 GB | 128 GB Unified RAM (Strix Halo, Mac) oder 96 GB RAM + GPU | Kleinstes GGUF; Experten-Offload in RAM |
| GGUF · Unsloth Dynamic | UD-IQ2_XXS | ~91 GB | 128 GB Unified RAM oder 96 GB RAM + 24-GB-GPU |   |
| GGUF · Unsloth Dynamic | UD-Q2_K_XL | ~97 GB | 128 GB Unified RAM oder 128 GB RAM + GPU |   |
| GGUF · Unsloth Dynamic | UD-IQ3_XXS | ~104 GB | 128 GB Unified RAM | Von Unsloth empfohlen (mind. 110 GB RAM) |
| GGUF · Unsloth Dynamic | UD-Q3_K_XL | ~128 GB | 192 GB RAM oder 2× 80 GB GPU |   |
| GGUF · Unsloth Dynamic | UD-IQ4_XS | ~137 GB | 192 GB RAM oder 2× 80 GB GPU |   |
| GGUF · Unsloth Dynamic | UD-Q4_K_XL | ~155 GB | 192 GB RAM, 256 GB Unified RAM oder 2× H100 80 GB | Experten unverändert in MXFP4, Rest Q8_0 |
| GGUF · bartowski | MXFP4 | ~156 GB | wie UD-Q4_K_XL | Experten in nativem MXFP4 |
| GGUF · Unsloth Dynamic | UD-Q8_K_XL | ~162 GB | 256 GB Unified RAM oder 3× H100 80 GB | Laut Unsloth verlustfrei; nur 7 GB größer als Q4 |
| GGUF · DSpark-Drafter | Q8_0 | +~11 GB | zusätzlich zum Hauptmodell | Spekulatives Decoding, laut Unsloth bis ~1,9× schneller |
| FP4 + FP8 (offiziell) | — | ~160 GB | 4× GB300 (Beispiel aus der Modellkarte) | Referenz-Precision; vLLM/SGLang |

## Quantisierungen — V4-Pro-0813 (1,6 T) und V4.1-Flash-1017 / -1214

| Modell · Format | Variante | VRAM / RAM | Mindest-Hardware | Hinweis |
| --- | --- | --- | --- | --- |
| V4-Pro · GGUF (Community) | Q2_K | ~574 GB | 768 GB RAM oder 8× H100 80 GB | teamblobfish; nicht von Unsloth |
| V4-Pro · GGUF (Community) | Q3_K_M | ~749 GB | 1 TB RAM oder 8× H200 141 GB | batiai |
| V4-Pro · GGUF · Unsloth Dynamic | UD-Q4_K_XL | ~850 GB | 1 TB RAM oder 8× H200 141 GB | Experten in MXFP4 |
| V4-Pro · GGUF · Unsloth Dynamic | UD-Q8_K_XL | ~873 GB | 1 TB+ RAM oder 8× B200 | Praktisch Original-Precision |
| V4.1-Flash · GGUF · Unsloth Dynamic | UD-IQ1_S | ~233 GB Datei · ~122 GB RAM | 128 GB RAM/Unified RAM, Engram per mmap auf SSD | Engram-Tabelle (~111–203 GB) bleibt auf der SSD |
| V4.1-Flash · GGUF · Unsloth Dynamic | UD-Q2_K_XL | ~335 GB Datei · ~200 GB RAM | 256 GB RAM + SSD |   |
| V4.1-Flash · GGUF · Unsloth Dynamic | UD-IQ3_XXS | ~395 GB Datei · ~234 GB RAM | 256 GB RAM + SSD |   |
| V4.1-Flash · GGUF · Unsloth Dynamic | UD-Q4_K_XL | ~501 GB Datei · ~298 GB RAM | 320 GB RAM + SSD | MXFP8-Engram: laut Unsloth Build aus PR #30817 nötig |
| V4.1-Flash · GGUF · Unsloth Dynamic | UD-Q8_K_XL | ~508 GB Datei · ~306 GB RAM | 320 GB RAM + SSD |   |
| V4.1-Flash · GGUF | mmproj-F16 | ~1 GB | zusätzlich | Vision-Projektor |

## Quantisierungen — Vollmodelle (V3 / V3.1 / V3.2 / R1)

| Format | Variante | VRAM / RAM | Mindest-Hardware | Hinweis |
| --- | --- | --- | --- | --- |
| GGUF · Unsloth Dynamic | UD-IQ1_S | ~130 GB | 2× H100 80 GB oder 192 GB Unified RAM | Kleinstes nutzbares GGUF; stark lossy |
| GGUF · Unsloth Dynamic | UD-IQ2_XXS | ~190 GB | 3× A100 80 GB oder 192+ GB Unified RAM | Bessere Qualität als IQ1 |
| GGUF · Unsloth Dynamic | UD-Q2_K_XL | ~240 GB | 3× A100 80 GB oder 256+ GB Unified RAM |   |
| GGUF | Q4_K_M | ~400 GB | 5× A100 80 GB | Standard-Empfehlung für Multi-GPU |
| FP8 (offiziell) | — | ~671 GB | 8–9× H100 80 GB | Referenz-Precision von DeepSeek; MTP-fähig |
| GGUF | Q8_0 | ~716 GB | 9× A100 80 GB |   |
| BF16 | — | ~1.342 GB | 17× H100 80 GB | Volles Gewicht · nur Forschung / Datacenter |

## Quantisierungen — Distilled-Modelle

| Modell | Format | Variante | VRAM | Hinweis |
| --- | --- | --- | --- | --- |
| Qwen-1.5B | GGUF | Q4_K_M | ~1 GB | Läuft auf jeder modernen GPU |
| Qwen-7B | GGUF | Q4_K_M | ~4,5 GB | Empfohlen für 6-GB-GPUs |
| Qwen-7B | GGUF | Q8_0 | ~7 GB |   |
| Llama-8B | GGUF | Q4_K_M | ~5 GB | Empfohlen für 6–8 GB VRAM |
| Llama-8B | GGUF | Q8_0 | ~8 GB |   |
| R1-0528-Qwen3-8B | GGUF | Q4_K_M | ~5 GB | Neuester Distill; ersetzt Llama-8B bei Ollama (deepseek-r1:8b) |
| R1-0528-Qwen3-8B | GGUF | Q8_0 | ~8,7 GB |   |
| Qwen-14B | GGUF | Q4_K_M | ~9 GB | Sweet-Spot für 12-GB-GPUs |
| Qwen-14B | GGUF | Q8_0 | ~15 GB |   |
| Qwen-32B | GGUF | Q4_K_M | ~20 GB | Benötigt 16–24 GB VRAM |
| Qwen-32B | GGUF | Q8_0 | ~34 GB |   |
| Llama-70B | GGUF | Q4_K_M | ~42 GB | 2× 24 GB GPU oder 48 GB+ Unified RAM |
| Llama-70B | GGUF | Q8_0 | ~75 GB | Nur Multi-GPU oder 80 GB+ Mac |

## Kontextabhängiger VRAM-Bedarf (V3 / R1 Q4_K_M, Multi-GPU)

| Kontextlänge | KV-Cache (F16) | KV-Cache (Q8) | Gesamt VRAM ca. |
| --- | --- | --- | --- |
| 4 K Token | ~0,3 GB | ~0,15 GB | ~400 GB |
| 16 K Token | ~1,2 GB | ~0,6 GB | ~401 GB |
| 128 K Token | ~9,2 GB | ~4,9 GB | ~409 GB |

## Kontextabhängiger VRAM-Bedarf (V4 UD-Q4_K_XL, Schätzung)

| Kontextlänge | V4-Flash KV (FP8 / F16) | V4-Flash gesamt | V4-Pro KV (FP8 / F16) | V4-Pro gesamt | V4.1-Flash KV (FP4) |
| --- | --- | --- | --- | --- | --- |
| 128 K Token | ~0,45 / ~0,9 GB | ~156 GB | ~0,65 / ~1,3 GB | ~851 GB | ~0,12 GB |
| 384 K Token | ~1,35 / ~2,7 GB | ~157–158 GB | ~1,9 / ~3,9 GB | ~852–854 GB | ~0,35 GB |
| 1 M Token | ~3,6 / ~7,2 GB | ~159–162 GB | ~5,2 / ~10,3 GB | ~855–860 GB | ~0,93 GB |

## Deployment

### Vollmodell — Empfohlene Option (Stand Dezember 2026) (API)

- **Endpoint:** api.deepseek.com
- **Flash (V4.1-Flash-1214):** deepseek-flash
- **Pro (V4-Pro-0813):** deepseek-v4-pro
- **Flash Input / Output:** $0,15 / $0,60 pro M Token
- **Pro Input / Output:** $0,66 / $1,98 pro M Token
- **Preise:** Off-Peak; zur Peak-Zeit doppelt
- **Abgeschaltet:** deepseek-chat, deepseek-reasoner (24.07.2026)

### Distilled — Consumer-Hardware (Ollama)

- **1.5B:** ollama run deepseek-r1:1.5b
- **7B:** ollama run deepseek-r1:7b
- **8B (R1-0528-Qwen3):** ollama run deepseek-r1:8b
- **14B:** ollama run deepseek-r1:14b
- **32B:** ollama run deepseek-r1:32b
- **70B:** ollama run deepseek-r1:70b

### Distilled — GUI mit GGUF-Auswahl (LM Studio)

- **7B / 8B:** Für 6-GB-GPUs — Q4_K_M wählen
- **14B:** Für 12-GB-GPUs — Q4_K_M wählen
- **32B:** Für 16–24-GB-GPUs — Q4_K_M wählen
- **Hinweis:** Thinking-Tokens sichtbar in LM Studio

### Vollmodell — GGUF Multi-GPU (llama.cpp)

- **Modell laden:** -m deepseek-v3-UD-IQ1_S.gguf
- **GPU-Offload:** -ngl 99
- **KV-Cache:** --cache-type-k q8_0 --cache-type-v q8_0

### V4 / V4.1 — GGUF mit Experten-Offload (llama.cpp)

- **V4 (Arch deepseek4):** ab Build b9840 (PR #24162)
- **MTP + DSpark:** ab Build b10228 (PR #25784)
- **V4.1 (Arch deepseek41):** ab Build b11870 (PR #31086)
- **Experten in RAM:** -ngl 99 --cpu-moe
- **DSpark-Drafter:** -md dspark-…-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 3
- **V4.1 Engram auf SSD:** --load-mode mmap --lazy-mode on

### Vollmodell — Multi-GPU (FP8) (vLLM)

- **Befehl:** vllm serve deepseek-ai/DeepSeek-V3
- **Tensor Parallel:** --tensor-parallel-size 8
- **Precision:** --dtype fp8
- **Kontextlimit:** --max-model-len 32768

### V4-Flash-0731 / V4-Pro-0813 (FP4 + FP8) (vLLM)

- **Befehl:** vllm serve deepseek-ai/DeepSeek-V4-Flash-0731 --trust-remote-code
- **Parallelisierung:** --data-parallel-size 4 --enable-expert-parallel
- **KV-Cache:** --kv-cache-dtype fp8 --block-size 256
- **DSpark:** --speculative-config '{"method":"dspark","num_speculative_tokens":7}'
- **Referenz-Hardware:** 1 Node mit 4× GB300

### Tool Use & Reasoning (vLLM)

- **Tool Calling:** --enable-auto-tool-choice --tool-call-parser deepseek_v3 (V3.1: deepseek_v31)
- **R1 / V3.1 Thinking:** --reasoning-parser deepseek_r1
- **FP8 KV-Cache:** --kv-cache-dtype fp8 (−50 %)

> **Hinweise:**  
>  · DeepSeek V3 / R1 (671 B) sind **keine Consumer-Hardware-Modelle**. Die kleinste GGUF-Quantisierung (IQ1_S ~130 GB) erfordert Multi-GPU oder Apple M3 Ultra 192 GB. Für Privatnutzung ist die **offizielle API** die praktikabelste Option.  
>  · **V4-Flash** (284 B, 13 B aktiv) ist das erste DeepSeek-Vollmodell, das auf einer Workstation läuft: UD-IQ1_S (~83 GB) bis UD-IQ3_XXS (~104 GB) passen in 128 GB Unified RAM (Strix Halo, Mac) oder in 96–128 GB System-RAM plus GPU, wenn die Experten mit `--cpu-moe` im RAM bleiben. Allein mit 6–24 GB VRAM läuft das Modell nicht.  
>  · V4 nutzt eine neue **Hybrid-Attention**: Compressed Sparse Attention (CSA, 4× komprimiert, mit Indexer) und Heavily Compressed Attention (HCA, 128× komprimiert) wechseln sich ab, dazu ein Sliding Window von 128 Token. Laut DeepSeek braucht V4-Pro bei 1M Kontext nur 10 % des KV-Caches von V3.2. Die KV-Werte in der V4-Tabelle oben sind aus der config.json abgeleitet (FP8 wie in vLLM, F16 doppelt) und nicht in llama.cpp gemessen.  
>  · V4-Experten liegen im Original schon in FP4. Deshalb ist UD-Q8_K_XL (~162 GB) kaum größer als UD-Q4_K_XL (~155 GB); bei Q4 werden nur die übrigen ~4 % der Gewichte kleiner.  
>  · **V4.1-Flash** (Sep. 2026) ist eine neue Architektur: Causal Encoder-Decoder mit 40 Layern, CSA2, FP4-KV-Cache (~890 Byte/Token) und einer 196 B großen Engram-Tabelle (n-gram-Speicher). Die Engram-Tabelle kann per mmap auf der SSD bleiben, deshalb braucht UD-IQ1_S trotz 233 GB Datei nur ~122 GB RAM. Ein V4.1-Pro gibt es bisher nicht (Stand Dezember 2026). V4.1-Flash-1214 ist laut Modellkarte ein Update mit gleicher Architektur (config.json unverändert), MIT-Lizenz, Unsloth-GGUFs liegen seit 14.12.2026 vor.  
>  · llama.cpp: V4 läuft im Mainline-Build ab b9840 (GGUF-Architektur `deepseek4`), V4.1 ab b11870 (`deepseek41`). Für V4.1 sind noch mehrere Bugs offen (z. B. Vulkan mit Flash Attention, Prompt-Cache mit Engram, Issue #34913 zu einer zu kurzen letzten Ubatch). Laut Unsloth-Modellkarte zu V4.1-Flash-1214 lädt Q8_0 im Mainline-llama.cpp, UD-Q8_K_XL (MXFP8) nur in Unsloths eigenem Build. PR #30817, auf den Unsloth früher verwies, ist geschlossen (nicht gemergt).  
>  · V4-Flash-Vision-Exp (Aug. 2026) ist ein experimentelles Vision-Modell auf V4-Flash-Basis mit gleicher GGUF-Größe plus ~1 GB mmproj. In der API ist es seit 10.09.2026 durch V4.1-Flash ersetzt.  
>  · API: `deepseek-chat` und `deepseek-reasoner` sind seit 24.07.2026 abgeschaltet. `deepseek-v4-flash` wird auf V4.1-Flash umgeleitet (seit 14.12.2026 ist das V4.1-Flash-1214, ebenso hinter `deepseek-flash`), `deepseek-v4-pro` bleibt mit V4-Pro-0813 erhalten.  
>  · Community-Distills wie „DeepSeek-V4-Pro-Qwen3.5-4B“ stammen nicht von DeepSeek. Offizielle V4-Distills gibt es nicht.  
>  · Die **Distilled-Modelle** (1.5B bis 32B) sind hingegen vollständig Consumer-tauglich — sie beherrschen Thinking/Reasoning auf Niveau, das deutlich über ihren Parameterzahlen liegt, weil das Verhalten direkt aus R1 (671 B) destilliert wurde.  
>  · Die aktiven Parameter der Vollmodelle betragen nur 37 B pro Forward-Pass (MoE-Routing) — bei ausreichend VRAM ermöglicht das eine vergleichsweise hohe Inferenzgeschwindigkeit trotz 671 B Gesamtparameter.  
>  · Multi-head Latent Attention (MLA) reduziert den KV-Cache-Footprint erheblich gegenüber klassischer Multi-Head-Attention: llama.cpp speichert pro Token und Layer nur einen komprimierten Vektor (512 + 64 Werte), bei V3/R1 also ~70 KB pro Token in F16 und ~9 GB bei 128k Kontext.  
>  · DeepSeek R1 wurde *ausschließlich per Reinforcement Learning* (GRPO) trainiert, ohne überwachtes Fine-Tuning (SFT) in der ersten Phase — ein für Open-Source ungewöhnlicher Trainingsansatz.  
>  · V3 0324 (März 2025): Drop-in-Update mit gleicher Architektur, deutlich verbesserten Coding- und Mathematik-Fähigkeiten.  
>  · V3.1 (Aug. 2025): Hybridmodell — Thinking-Modus ist schaltbar, ohne zwei separate Modelle laden zu müssen.  
>  · V3.1-Terminus (Sep. 2025): Bugfix-Update von V3.1 mit gleicher Architektur; weniger Sprachmix (Chinesisch/Englisch), bessere Code- und Search-Agenten.  
>  · V3.2-Exp (Sep. 2025): Ergänzt MLA um DeepSeek Sparse Attention (DSA). Ein Lightning-Indexer wählt pro Token die relevanten 2.048 Kontext-Token aus. Senkt die Inferenzkosten bei langem Kontext (bis 160k Token) spürbar, bei nahezu gleicher Ausgabequalität wie V3.1-Terminus.  
>  · V3.2 (Dez. 2025): Finale Version auf Basis von V3.2-Exp mit Thinking während der Tool-Nutzung. V3.2-Speciale ist eine reine Reasoning-Variante ohne Tool Calling.  
>  · R1-0528 (Mai 2025): Post-Training-Update von R1 mit gleicher Architektur, aber deutlich tieferen Reasoning-Chains (AIME 2025: 70 % → 87,5 %) sowie neu unterstütztem Function Calling und JSON-Output.  
>  · Multi-Token Prediction (MTP) beschleunigt den Durchsatz bei Server-Deployments — nicht alle Inference-Engines unterstützen dies vollständig.  
>  · FP8 ist die von DeepSeek empfohlene Referenz-Precision für V3/R1 (~671 GB VRAM, z. B. 8× H200 141 GB; 8× H100 80 GB reichen nicht ganz). vLLM unterstützt neben NVIDIA CUDA auch AMD ROCm (MI300X/MI325X) für Multi-GPU-Setups.  
>  · Distilled 32B (Qwen-Basis): Auf einer 16-GB-GPU läuft Q4_K_M (~20 GB) nur mit knappem Puffer — langer Reasoning-Kontext kann zum Überlauf führen; 24 GB empfohlen.  
>  · Lizenz: MIT für alle V3-, V4-, V4.1- und R1-Varianten (inkl. Distilled), laut den Hugging-Face-Modellkarten auch für die Gewichte.
