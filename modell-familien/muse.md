# Muse (Meta)

*Meta Superintelligence Labs · Dense & MoE, Vision, Agentic · seit August 2026 (offene Gewichte) · Stand Dezember 2026*

**Merkmale:** muse-glimmer / muse-spark · MoE (Spark Open) · Agentic · Gated Attention · Sliding Window (Glimmer) · Vision · Reasoning-Effort

## Architektur & Parameter

### Muse Glimmer 1.5 30B (Dense, Vision)

- **Parameter:** ~29,6 B (inkl. 1,8 B Vision-Encoder)
- **Layer:** 52 (39 Sliding Window + 13 Global)
- **Hidden / FFN:** 6.656 / 19.968 (SwiGLU)
- **Attention Heads:** 32 (GQA: 2 KV-Heads, Head-Dim 128, gated)
- **Attention-Muster:** 3× lokal (Fenster 2.048), dann 1× global
- **Kontextfenster:** 1 M Token (1.048.576)
- **Vokabular:** 202.048
- **Eingabe:** Text · Bild · Video (Ausgabe: Text)
- **Besonderheit:** Reasoning-Effort low bis xhigh (Standard xhigh); Wissensstand 28.02.2026
- **Veröffentlicht:** 18. Dezember 2026
- **Lizenz:** Apache 2.0 (plus Meta Usage Policy)

### Muse Glimmer 30B (Dense, Vision, abgelöst)

- **Parameter:** ~29,6 B (inkl. 1,8 B Vision-Encoder)
- **Layer:** 52 (39 Sliding Window + 13 Global)
- **Attention Heads:** 32 (GQA: 2 KV-Heads, Head-Dim 128, gated)
- **Kontextfenster:** 128k+ Token (131.072)
- **Vokabular:** 202.048
- **Eingabe:** Text · Bild (Ausgabe: Text)
- **Besonderheit:** Für Always-on-Agenten auf Consumer-Hardware; Quantisierter DFlash-Drafter für Speculative Decoding
- **Nachfolger:** Glimmer 1.5 (gleiche Architektur, 1M Kontext, Video)
- **Veröffentlicht:** 10. August 2026
- **Lizenz:** Apache 2.0

### Muse Spark Open 816B-A42B (MoE 8/256, Vision, Thinking)

- **Aktive Parameter:** 42 B
- **Parameter gesamt:** 816 B (Hugging Face-Metadaten: 822 B)
- **Experten:** 8 aktiv / 256
- **Layer:** 62 (Hidden 8.192)
- **Attention:** GQA, 128 Heads, 16 KV-Heads, Head-Dim 64 (gated, QK-Norm)
- **Kontextfenster:** 1 M Token
- **Vokabular:** 202.048 (Embeddings nicht gekoppelt)
- **Eingabe:** Text · Bild · Video · Audio (Ausgabe: Text), 1,8-B-Perception-Encoder
- **Besonderheit:** Reasoning-Effort low bis xhigh (Standard xhigh)
- **Gewichte:** BF16 ~1,65 TB · NVFP4 ~537 GB; Zugriff auf Hugging Face nur nach manueller Freigabe
- **Veröffentlicht:** 15. Oktober 2026
- **Lizenz:** Muse Model License (eigene Lizenz, siehe Hinweise)

## VRAM-Kompatibilität (Q4-Quantisierung)

| Modell | Typ | VRAM Q4 | 6 GB VRAM (z. B. NVIDIA A2000) | 12 GB VRAM (z. B. RTX 3060 Ti) | 16 GB VRAM (z. B. RTX 4060 Ti) | 24 GB VRAM (z. B. Intel Arc Pro B60) | CPU · 16 GB RAM (z. B. Ryzen 7 (AM4)) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer 1.5 / 1.0 (30 B) | Dense Vision | ~15,7 GB | **Nicht möglich**: Selbst UD-IQ2_XXS (10,7 GB) sprengt 6 GB | **Grenzbereich**: Nur UD-IQ2_XXS (10,7 GB) mit kurzem Kontext; deutlicher Qualitätsverlust | **Grenzbereich**: Q4 passt nicht; UD-Q3_K_XL (14,1 GB) mit ~32k Kontext | **Komfortabel**: Q4_K_XL (15,7 GB) mit 128k Kontext (~1,8 GB KV); Q5_K_M (19,2 GB) mit kürzerem Kontext | **Nicht möglich**: Q4 sprengt 16 GB RAM; IQ2_XXS (10,7 GB) lässt kaum Platz fürs System · ~3 Tok/Sek (Schätzung) |
| Muse Spark Open (816 B, 42 B aktiv) | MoE 8/256 Vision | ~506 GB | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: Selbst UD-IQ1_S braucht ~176 GB | **Nicht möglich**: Nur Workstation mit ≥ 256 GB RAM (IQ1) oder Datacenter; zwei Mac Studio M5 Ultra (~1 TB) für NVFP4 |

## Fähigkeiten & Modalitäten

| Modell | Text | Code | Vision | Thinking | Function Calling | Multilingual | Kontext | Lizenz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer 1.5 30B | ✅ | ✅ | ✅ (Bild und Video) | ✅ (Reasoning-Effort low bis xhigh) | ✅ (Agentisches Tool-Use) | ◐ (Sprachabdeckung in den Quellen nicht belegt) | 1M | Apache 2.0 |
| Muse Glimmer 30B | ✅ | ✅ | ✅ (nur Bild, kein Video) | ◐ (Reasoning-Effort nur für 1.5 belegt) | ✅ (Agentisches Tool-Use) | ◐ (Sprachabdeckung in den Quellen nicht belegt) | 128k+ | Apache 2.0 |
| Muse Spark Open 816B | ✅ | ✅ | ✅ (Bild, Video und Audio als Eingabe) | ✅ (Reasoning-Effort low bis xhigh) | ✅ (Agentisches Tool-Use) | ◐ (Sprachabdeckung in den Quellen nicht belegt) | 1M | Muse Model License |

## Quantisierungen

| Modell | Format | Variante | VRAM | Hinweis |
| --- | --- | --- | --- | --- |
| Glimmer 1.5 30B | GGUF | UD-IQ2_XXS | ~10,7 GB | Kleinste Stufe (unsloth); nur als Notlösung für 12-GB-Karten |
| Glimmer 1.5 30B | GGUF | UD-Q3_K_XL | ~14,1 GB | UD-IQ3_XXS ~13,1 GB, UD-IQ3_M ~13,4 GB; für 16-GB-Karten |
| Glimmer 1.5 30B | GGUF | UD-Q4_K_XL | ~15,7 GB | UD-IQ4_XS ebenfalls ~15,7 GB; empfohlen für 24-GB-Karten |
| Glimmer 1.5 30B | GGUF | NVFP4 | ~16,4 GB | Sinnvoll auf Blackwell-GPUs mit nativem FP4 |
| Glimmer 1.5 30B | GGUF | UD-Q5_K_M | ~19,2 GB | UD-Q5_K_XL ~21,8 GB; UD-Q6_K_XL ~26,2 GB |
| Glimmer 1.5 30B | GGUF | Q8_0 | ~29,6 GB | 32-GB-Karte oder 48 GB Unified Memory; BF16 ~55,7 GB |
| Glimmer 30B (1.0) | GGUF | K-Quant-Dynamic | < 20 GB | Meta nennt unter 20 GB für das 4-Bit-Sprachmodell; K-Quant-17GB als kleinere Variante. Gleiche Architektur wie 1.5, Dateigrößen daher ähnlich |
| Spark Open 816B | GGUF | UD-IQ1_S | ~176 GB | UD-IQ1_M ~209 GB; kleinste Stufe (unsloth) |
| Spark Open 816B | GGUF | UD-IQ2_XXS | ~226 GB | UD-IQ2_S ~275 GB, UD-Q2_K_XL ~311 GB |
| Spark Open 816B | GGUF | UD-IQ3_XXS | ~340 GB | UD-Q3_K_XL ~401 GB |
| Spark Open 816B | GGUF | UD-Q4_K_XL | ~506 GB | Von unsloth als Standard für llama.cpp genannt |
| Spark Open 816B | NVFP4 (offiziell) | — | ~537 GB | Meta nennt mindestens 700 GB VRAM inkl. KV-Cache; Multi-GPU Blackwell |
| Spark Open 816B | BF16 (offiziell) | — | ~1,65 TB | Meta nennt rund 2 TB VRAM-Budget |

## KV-Cache nach Kontextlänge (f16, zusätzlich zu den Gewichten)

| Kontextlänge | Glimmer 30B (Sliding Window) | Spark Open 816B (alle Layer global angenommen) |
| --- | --- | --- |
| 8 K Token | ~0,2 GB | ~2,1 GB |
| 32 K Token | ~0,5 GB | ~8,3 GB |
| 128 K Token | ~1,8 GB | ~33,3 GB |
| 256 K Token | ~3,6 GB | ~66,6 GB |
| 1 M Token | ~14,0 GB | ~266 GB |

## Deployment

### GGUF, KV- und MoE-Optimierung (llama.cpp)

- **Architekturen:** muse-glimmer · muse-spark
- **KV-Quantisierung:** --cache-type-k q8_0 --cache-type-v q8_0
- **GPU-Offload:** -ngl 999
- **MoE-Experten in RAM:** --n-cpu-moe (nur Spark Open)
- **Sampling Glimmer:** --temp 1.0 --top-p 0.95 --top-k 64
- **Sampling Spark Open:** --temp 1.0 --top-p 1.0 --top-k 0
- **GGUF-Quelle:** unsloth (Glimmer 1.5, Spark Open)

### Eigene Laufzeiten (Meta)

- **Glimmer 1.5:** muse-inference (lokale Inferenz-Engine von Meta)
- **Spark Open (Mac):** MLX auf zwei Mac Studio M5 Ultra (je bis 512 GB)
- **Spark Open (Server):** NVFP4 auf Multi-GPU Blackwell, BF16 mit ~2 TB VRAM
- **Cloud:** SageMaker AI, Google Cloud Model Garden, Microsoft Foundry
- **Reasoning-Effort:** low · medium · high · xhigh (Standard); high/xhigh für Coding und Tool-Ketten

> **Hinweise:**  
>  · VRAM-Werte gelten für UD-Q4_K_XL (unsloth) *ohne* KV-Cache und ohne mmproj. Die Größen stammen von den Hugging-Face-Seiten von unsloth und Meta. Für den Vision-Encoder liegen keine mmproj-Größen vor, rechne mit etwa 1 bis 2 GB zusätzlich.  
>  · Die KV-Cache-Werte sind aus den Modellkarten berechnet (f16, Dezimal-GB). Glimmer hat 52 Layer, davon nur 13 mit globaler Attention und 2 KV-Heads. Das sind ~13 KB pro Token. Die 39 Sliding-Window-Layer (Fenster 2.048) kosten konstant etwa 0,08 GB. Deshalb braucht Glimmer bei 1M Kontext nur rund 14 GB. Das gilt, wenn die Laufzeit den Sliding-Window-Cache wirklich auf das Fenster begrenzt. Sonst liegt der Wert deutlich höher.  
>  · Spark Open: Die Modellkarte nennt 62 Layer, 16 KV-Heads und Head-Dim 64, aber kein Attention-Muster. Die Tabelle nimmt deshalb alle Layer als global an (~254 KB pro Token). Hat das Modell lokale Layer, fällt der echte Wert niedriger aus.  
>  · Bei MoE-Modellen müssen alle Experten im Speicher liegen. Spark Open braucht daher auch mit nur 42 B aktiven Parametern rund 500 GB für Q4. Experten-Offload in den System-RAM hilft erst ab Workstations mit mehreren hundert GB RAM.  
>  · Lizenz: Glimmer steht unter Apache 2.0 (zusätzlich gilt Metas Usage Policy). Spark Open steht unter der Muse Model License. Lizenz und Usage Policy müssen jeder Kopie und jedem abgeleiteten Modell beiliegen, Produkte müssen „Built with Muse Spark Open“ anzeigen. Anbieter von Model-as-a-Service mit mehr als 20 Mio. USD Umsatz in 12 Monaten brauchen eine separate Vereinbarung mit Meta. Der Zugriff auf Hugging Face muss beantragt werden und wird manuell freigegeben.  
>  · Muse Spark (April 2026) und Muse Spark 1.1 (Juli 2026) erschienen nur als gehostete API ohne Gewichte und fehlen deshalb in den Tabellen. Spark Open ist das erste offene Modell der Spark-Linie.  
>  · Die Angaben zu Glimmer 1.0 und 1.5 stammen aus Modellkarten, die sich teils widersprechen (etwa beim Veröffentlichungsdatum von 1.0). Kontext, Video-Eingabe und GGUF-Größen sind nur für 1.5 belegt. Die Sprachabdeckung (Multilingual) nennt keine der Quellen.
