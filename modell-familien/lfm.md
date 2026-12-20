# LFM (Liquid Foundation Models)

*Liquid AI · LFM Open License v1.0 (frei bis 10 Mio. USD Jahresumsatz) · Hybrid-Architektur (Conv + GQA, ab LFM3 zusätzlich Sliding-Window-Attention) · 32k–256k Kontext · Edge/On-Device-Fokus · Stand Dezember 2026*

**Merkmale:** lfm2 · lfm2moe · lfm3 · Thinking Mode · Function Calling / MCP · Vision · Audio · Omni · Decision (d1) · Embedding / ColBERT / Encoder

## LFM3 (Oktober 2026): Architektur & Parameter

### LFM3-1.7B (Dense, Neu)

- **Parameter gesamt:** 1,73 B
- **Architektur:** Tri-Hybrid Conv + SWA + Global (lfm3)
- **Layer:** 24 (13 Conv · 5 SWA · 6 Global)
- **Kontextfenster:** 256k Token (262.144)
- **Attention:** 16 Heads / 4 KV-Heads (GQA), head_dim 128, SWA-Fenster 256
- **KV-Cache (f16):** 12 KiB/Token → 1,5 GB @128k · 3,0 GB @256k
- **Modalitäten:** Text · Reasoning · Function Calling · MCP
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### LFM3-VL-2B (Dense)

- **Parameter gesamt:** 1,92 B (1,73 B LM + 164 M Vision + 25 M Projektor)
- **Sprachmodell:** LFM3-1.7B-Backbone (lfm3)
- **Vision-Encoder:** 14 Layer (8 Conv · 6 Attention), eigene LFM3-Entwicklung
- **Kontextfenster:** 128k Token
- **Eingabe:** Text · Bild · Video (2 fps)
- **Modalitäten:** Vision · Reasoning · Function Calling
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### LFM3-Audio-2B (Dense)

- **Parameter gesamt:** ~2 B
- **Aufbau:** LFM3-Backbone + kausaler Audio-Encoder + LiquidCodec
- **Kontextfenster:** 32k Token
- **Eingabe:** Text · Audio (16 kHz)
- **Ausgabe:** Text · Sprache (24 kHz) · gemischt
- **Funktionen:** ASR · TTS · Sprach-Chat · Tool Calls · optional Reasoning
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### LFM3-Omni-2B (Dense)

- **Parameter gesamt:** 2,17 B
- **Aufbau:** LFM3-Backbone + Vision- und Audio-Encoder + LiquidCodec
- **Kontextfenster:** 32k Token
- **Eingabe:** Text · Bild · Video mit Ton · Audio
- **Ausgabe:** Text · Sprache (24 kHz) · gemischt
- **Reasoning:** Nein (Non-Reasoning-Modell)
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### d1-2B (Decision) (Dense)

- **Parameter gesamt:** 1,92 B
- **Basis:** LFM3-VL-2B (löst d1-3B ab)
- **Kontextfenster:** 128k Token
- **Eingabe:** Zustand (Text/JSON) · Bild · Video · benannte Fragen
- **Ausgabe:** Typisierte Antworten mit Wahrscheinlichkeit, ein Forward-Pass, keine Token-Generierung
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### d1-Omni-2B (Decision) (Dense)

- **Parameter gesamt:** 2,17 B
- **Basis:** LFM3-Omni-2B
- **Kontextfenster:** 128k Token
- **Eingabe:** wie d1-2B, zusätzlich Audio und gesprochene Fragen
- **Ausgabe:** Typisierte Antworten mit Wahrscheinlichkeit, keine Text- oder Sprachausgabe
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

## LFM2 / LFM2.5: Architektur & Parameter (Textmodelle)

### LFM2.5-230M (Dense)

- **Parameter gesamt:** ~230 M
- **Architektur:** Hybrid Conv + Attention (lfm2)
- **Layer:** 14 (8 Conv · 6 GQA)
- **Kontextfenster:** 32k Token (Modellkarte; GGUF-Header 128k)
- **Attention:** 16 Heads / 8 KV-Heads (GQA)
- **Modalitäten:** Text · Reasoning · Function Calling · MCP
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### LFM2.5-1.2B-Instruct (Dense)

- **Parameter gesamt:** 1,2 B
- **Architektur:** Hybrid Conv + Attention (lfm2)
- **Layer:** 16 (10 Conv · 6 GQA)
- **Kontextfenster:** 32k Token (Modellkarte)
- **Attention:** 32 Heads / 8 KV-Heads (GQA)
- **Modalitäten:** Text · Function Calling
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### LFM2.5-1.2B-Thinking (Dense)

- **Parameter gesamt:** 1,2 B
- **Architektur:** Hybrid Conv + Attention (lfm2)
- **Layer:** 16 (10 Conv · 6 GQA)
- **Kontextfenster:** 32k Token (Modellkarte)
- **Fokus:** Mathematik & Logik, Chain-of-Thought
- **Modalitäten:** Text · Reasoning
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### LFM2.5-2.6B (Dense)

- **Parameter gesamt:** ~2,6 B
- **Architektur:** Hybrid Conv + Attention (lfm2)
- **Layer:** 30 (22 Conv · 8 GQA)
- **Kontextfenster:** 128k Token (131.072)
- **Attention:** 32 Heads / 8 KV-Heads (GQA)
- **Modalitäten:** Text · Reasoning · Function Calling · MCP
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### LFM2.5-8B-A1B (MoE 4/32)

- **Aktive Parameter:** ~1,5 B
- **Parameter gesamt:** 8 B
- **Experten:** 4 aktiv / 32
- **Layer:** 24 (18 Conv · 6 GQA)
- **Kontextfenster:** 128k Token
- **Modalitäten:** Text · Function Calling · MCP
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### LFM2.5-24B-A2B (MoE 4/64, Flagship)

- **Aktive Parameter:** 2,45 B
- **Parameter gesamt:** 24,0 B
- **Experten:** 4 aktiv / 64
- **Layer:** 40 (30 Conv · 10 GQA)
- **Kontextfenster:** 128k Token (131.072)
- **KV-Cache (f16):** 20 KiB/Token → 2,5 GB @128k
- **Modalitäten:** Text · Reasoning (immer an) · Function Calling
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

### LFM2-24B-A2B (MoE 4/64)

- **Aktive Parameter:** ~2 B
- **Parameter gesamt:** 24 B
- **Experten:** 4 aktiv / 64
- **Layer:** 40 (30 Conv · 10 GQA)
- **Kontextfenster:** 32k Token (Modellkarte; GGUF-Header 128k)
- **Modalitäten:** Text
- **Lizenz:** LFM Open License v1.0 (<10 Mio. USD frei)

## VRAM-Kompatibilität (reale GGUF-Dateigrößen aus models_cache.json bzw. Hugging Face)

| Modell | Typ | Größe (Quant) | 6 GB VRAM (z. B. NVIDIA A2000) | 12 GB VRAM (z. B. RTX 3060 Ti) | 16 GB VRAM (z. B. RTX 4060 Ti) | 24 GB VRAM (z. B. RTX 3090 / 4090) | CPU · 16 GB RAM (z. B. Ryzen 7 (AM4)) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LFM3-1.7B | Dense | ~1,02–1,72 GB (Q4_K_M / Q8_0) | **Komfortabel**: Q8_0 plus voller 256k-KV-Cache (3,0 GB) ≈ 5 GB | **Ultra-Leicht**: Voller 256k-Kontext mit viel Reserve | **Ultra-Leicht**: Mehrere Instanzen mit langem Kontext parallel | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Sehr gut**: ~1 GB bei 4 Bit, für Laptops und Phones ausgelegt |
| LFM3-VL-2B | Dense | ~1,02 GB + 0,19 GB mmproj (Q4_K_M + Q8_0) | **Komfortabel**: Mit mmproj ~1,2 GB; 128k-KV-Cache 1,5 GB passt dazu | **Ultra-Leicht**: Auch Q8_0 mit langem Video-Kontext | **Ultra-Leicht**: Viel Reserve für Bild-/Video-Batches | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Gut nutzbar**: Text flott; Bild- und Video-Encoding kostet auf der CPU spürbar Zeit |
| LFM3-Audio-2B | Dense | ~1,02 GB + 0,28 GB mmproj (Q4_K_M + Q8_0) | **Komfortabel**: ~1,3 GB plus 0,4 GB KV bei 32k | **Ultra-Leicht**: Platz für ASR- und TTS-Instanzen parallel | **Ultra-Leicht**: Viel Reserve | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Gut nutzbar**: Echtzeit-Sprache auf CPU nicht garantiert (Schätzung) |
| LFM3-Omni-2B | Dense | ~1,02 GB + 0,47 GB mmproj (Q4_K_M + Q8_0) | **Komfortabel**: ~1,5 GB plus 0,4 GB KV bei 32k | **Ultra-Leicht**: Auch Q8_0 + BF16-mmproj (~2,6 GB) problemlos | **Ultra-Leicht**: Viel Reserve für Video mit Ton | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Gut nutzbar**: Speicher kein Problem; Video- und Sprachpfad auf CPU langsamer (Schätzung) |
| d1-2B / d1-Omni-2B | Dense | ~1,72 GB + 0,19 / 0,30 GB mmproj (Q8_0) | **Gut**: Gewichte ~2 GB; mit `-ub 8192` wächst der Compute-Puffer deutlich (Größe nicht dokumentiert) | **Ultra-Leicht**: Großer Batch-Puffer passt sicher | **Ultra-Leicht**: Viel Reserve | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Gut nutzbar**: Nur ein Forward-Pass pro Anfrage, keine Token-Generierung |
| LFM2.5-230M | Dense | ~0,18 GB (Q6_K) | **Ultra-Leicht**: Kleinstes Textmodell der Familie; nicht messbarer Fußabdruck | **Ultra-Leicht**: Praktisch kostenlos in VRAM | **Ultra-Leicht**: Dutzende parallele Instanzen möglich | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Sehr gut**: Läuft auch auf schwächster CPU/Edge-Hardware flott |
| LFM2.5-1.2B-Instruct | Dense | ~1,16 GB (Q8_0) | **Ultra-Leicht**: Verschwindend kleiner Fußabdruck; massig Puffer | **Ultra-Leicht**: Praktisch kostenlos in VRAM | **Ultra-Leicht**: Dutzende parallele Instanzen möglich | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Sehr gut**: Zielplattform Wearables/Phones, läuft auch ohne GPU flott |
| LFM2.5-1.2B-Thinking | Dense | ~1,16 GB (Q8_0) | **Ultra-Leicht**: Passt mehrfach parallel in 6 GB | **Ultra-Leicht**: Kaum messbarer VRAM-Verbrauch | **Ultra-Leicht**: Viel Reserve für langen Kontext | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Sehr gut**: Reasoning läuft auch CPU-only ausreichend schnell |
| LFM2.5-2.6B | Dense | ~1,56 GB (Q4_K_M) | **Ultra-Leicht**: Passt mehrfach parallel in 6 GB | **Ultra-Leicht**: Kaum messbarer VRAM-Verbrauch | **Ultra-Leicht**: Viel Reserve für langen Kontext | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Sehr gut**: Auch CPU-only flott dank kompakter Größe |
| LFM2.5-VL-3B | Dense | ~1,56 GB + 0,54 GB mmproj (Q4_K_M + Q8_0) | **Komfortabel**: ~2,1 GB plus 0,5 GB KV bei 32k | **Ultra-Leicht**: Auch Q8_0 (2,7 GB + mmproj) mit viel Reserve | **Ultra-Leicht**: Viel Reserve für Bild-Batches | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Gut nutzbar**: Liquid nennt <3,3 GB Speicher und 116 tok/s auf Ryzen AI Max+ 395 |
| LFM2.5-8B-A1B | MoE 4/32 | ~3,67–4,51 GB (Q3_K_M / Q4_0) | **Komfortabel**: Beide Quants passen; Reserve für KV-Cache | **Sehr komfortabel**: Viel Platz für 128k Kontext | **Sehr komfortabel**: Auch höhere Quants möglich | **Ultra-Leicht**: Massig Platz für Parallel-Sessions | **Gut nutzbar**: Nur ~1,5 B aktive Parameter → schnell auch auf CPU |
| LFM2.5-24B-A2B | MoE 4/64 | ~8,88 / 13,53 GB (QAD-Q2_K_L / Q4_K_M) | **Nicht vollständig**: Selbst QAD-Q2_K_L (8,9 GB) zu groß; nur mit Experten-Offload in den RAM (`--n-cpu-moe`) | **Knapp möglich**: Nur QAD-Q2_K_L: ~2,8 GB Rest reichen gerade für 128k KV (2,5 GB) | **Knapp möglich**: Q4_K_M passt, ~2,2 GB Rest → Kontext bis ca. 100k | **Komfortabel**: Q4_K_M mit vollem 128k-Kontext oder Q6_K (18,3 GB) | **Gut nutzbar**: QAD-Q2_K_L passt bequem; Q4_K_M nur knapp. 2,45 B aktive Parameter halten das Tempo brauchbar |
| LFM2-24B-A2B | MoE 4/64 | ~13,4 GB (Q4_K_M) | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: 13,4 GB > 12 GB, kein Puffer | **Knapp möglich**: Passt (~13,4 GB), aber nur ~2,6 GB für KV-Cache/Kontext übrig | **Komfortabel**: ~10 GB Reserve für langen Kontext | **Knapp nutzbar**: Passt knapp in 16 GB RAM; nur ~2 B aktive Parameter halten Speed dennoch brauchbar |

## Fähigkeiten & Features (Textmodelle)

| Modell | Text | Thinking | Function Calling | MCP | Formate | Kontext (offiziell) |
| --- | --- | --- | --- | --- | --- | --- |
| LFM3-1.7B | ✅ | ✅ | ✅ | ✅ | HF · GGUF · MLX · ONNX · FP8 · NVFP4 | 256k |
| LFM2.5-230M | ✅ | ✅ | ✅ | ✅ | HF · GGUF | 32k |
| LFM2.5-1.2B-Instruct | ✅ | ❌ | ✅ | ✅ | HF · GGUF · MLX · ONNX | 32k |
| LFM2.5-1.2B-Thinking | ✅ | ✅ | ❌ | ❌ | HF · GGUF · MLX · ONNX | 32k |
| LFM2.5-2.6B | ✅ | ✅ | ✅ | ✅ | HF · GGUF | 128k |
| LFM2.5-8B-A1B | ✅ | ✅ | ✅ | ✅ | HF · GGUF · MLX · ONNX | 128k |
| LFM2.5-24B-A2B | ✅ | ✅ | ✅ | ◐ | HF · GGUF · MLX · ONNX · FP8 | 128k |
| LFM2-24B-A2B | ✅ | ❌ | ❌ | ❌ | HF · GGUF · MLX | 32k |

## Liquid Nanos & Spezialmodelle

| Modell | Parameter | Aufgabe | Kontext | Details |
| --- | --- | --- | --- | --- |
| LFM2.5-Embedding-350M | ~354 M | Dense-Vektor-Embeddings (Bi-Encoder) | 512 Tok. (Doc) | 1024-dim. Vektor pro Query/Dokument, Cosine-Similarity, 11 Sprachen, kleinster/schnellster Vektor-Index |
| LFM2.5-ColBERT-350M | ~353 M | Late-Interaction-Retrieval / Reranking | 512 / 32 Tok.<br>(Doc/Query) | 128-dim. Vektor pro Token, MaxSim-Scoring, höhere Retrieval-Qualität als Dense-Embedding, benötigt PyLate |
| LFM2.5-Encoder-230M / -350M | ~230 M / ~355 M | Bidirektionaler Encoder (Masked LM) als Fine-Tuning-Basis | 8k | Juli 2026. LFM2-Backbone mit nicht-kausaler Attention, 15 Sprachen; für Klassifikation, Token-Klassifikation (z. B. PII), Retrieval und Reranking. Fertige Ableger: Prompt-Router, Policy-Linter, Spellchecker |
| LFM2.5-VL-1.6B-Extract | ~1,6 B<br>(1,2B LM + ~400M Vision) | Vision → strukturiertes JSON | 128k | Einzelbild, dynamische Auflösung, YAML-Feld-Definition im System-Prompt, Greedy Decoding empfohlen |
| LFM2.5-VL-450M-Extract | ~450 M<br>(350M LM + ~100M Vision) | Vision → strukturiertes JSON (Edge) | 128k | Kompakteste VL-Extract-Variante, für Edge-Geräte / hohes Volumen ausgelegt |
| LFM2.5-VL-3B | ~3 B<br>(2,6B LM + ~400M SigLIP2) | Allgemeines Vision-Language-Modell | 32k | August 2026. Nachfolger von LFM2-VL-3B: Grounding/Objekterkennung, ganzseitiges OCR mit Layout-Annotation. Für Single-Turn-Aufgaben mit hohem Durchsatz gedacht, nicht für langen Kontext |
| LFM2.5-DSpark (1.2B / 2.6B / 8B-A1B / 24B-A2B / VL-3B) | ~0,3 B<br>(2.6B-Drafter: 328 M) | Draft-Modelle für Speculative Decoding | – | August bis Oktober 2026. Laut Liquid 2–3× schnelleres Decoding bei identischer Ausgabe. Offiziell für SGLang und Apple Metal beschrieben; GGUF-Dateien liegen vor (2.6B-Drafter Q4_K_M: 0,19 GB), ob llama.cpp DSpark als Draft nutzen kann, ist nicht dokumentiert |

> **Liquid AI & LFM:** Liquid Foundation Models (LFM) basieren laut Liquid AI auf einer aus Dynamical-Systems-/Signal-Processing-Prinzipien abgeleiteten Architektur statt einem reinen Transformer. LFM2 und LFM2.5 kombinieren kurze, gated Convolution-Blöcke (Kernel 3) mit wenigen Attention-Layern: Beim 1.2B sind es 6 von 16 Layern, beim 2.6B 8 von 30, beim 24B-A2B 10 von 40. Laut config.json nutzen alle LFM2.5-Modelle Grouped-Query-Attention mit 8 KV-Heads. Die früher hier stehende Angabe „volle Attention ohne GQA“ kam aus älteren GGUF-Scans ohne KV-Head-Feld und war falsch. Die GGUF-Architektur-Kennung lautet `lfm2` (dense) bzw. `lfm2moe` (MoE).
>
> **LFM3 (27.10.2026):** Erste Generation mit neuer „Tri-Hybrid“-Architektur und GGUF-Kennung `lfm3`. Die 24 Layer von LFM3-1.7B teilen sich in 13 gated Convolutions (Kernel jetzt 7), 5 Sliding-Window-Attention-Layer mit 256 Token Fenster und 6 globale Attention-Layer (16 Heads, 4 KV-Heads, head_dim 128, partielles RoPE). Pretraining auf 22T Token, die letzten 3,5T davon als Mid-Training zur Kontext-Erweiterung auf 256k. Alle sechs nachtrainierten Modelle (1.7B, VL-2B, Audio-2B, Omni-2B, d1-2B, d1-Omni-2B) bauen auf LFM3-1.7B-Base auf, das ebenfalls offen verfügbar ist. Die Familie heißt „2B-Klasse“, das Textmodell selbst hat 1,73 B Parameter.
>
> **KV-Cache-Rechnung (Hybrid):** Nur die Attention-Layer brauchen einen mit dem Kontext wachsenden KV-Cache. Bei LFM3 sind das die 6 globalen Layer: 6 × 2 × 4 KV-Heads × 128 × 2 Byte = 12 KiB pro Token, also 0,4 GB bei 32k, 1,5 GB bei 128k (deckt sich mit Liquids Angabe von 1,6 GB dezimal) und 3,0 GB bei 256k. Die 5 SWA-Layer halten nur 256 Token (~2,5 MB), der Conv-State der 13 Conv-Layer liegt bei ~0,6 MB pro Sequenz. LFM2.5-Modelle mit 6 Attention-Layern kommen ebenfalls auf 12 KiB pro Token, das 2.6B auf 16 KiB, die 24B-A2B-Modelle auf 20 KiB. Dazu kommt ein Compute-Puffer von ~0,25 GB (aus models_cache.json).
>
> **Lizenz:** Alle Modelle von LFM2 bis LFM3 stehen unter der „LFM Open License v1.0“ (Kennung `lfm1.0`), LFM3 bringt keine neue Lizenz. Download, Ausführen und Fine-Tuning sind kostenlos, auch kommerziell, solange das einsetzende Unternehmen unter 10 Mio. USD Jahresumsatz bleibt. Darüber ist eine kommerzielle Lizenz nötig. Gemeinnützige Organisationen sind für nicht-kommerzielle und Forschungszwecke von der Grenze ausgenommen.
>
> **Kontextfenster:** Innerhalb von LFM3 nennen die Modellkarten unterschiedliche Werte. Das Textmodell LFM3-1.7B ist für 256k freigegeben, LFM3-VL-2B, d1-2B und d1-Omni-2B für 128k, LFM3-Audio-2B und LFM3-Omni-2B nur für 32k. Bei LFM2.5-230M, -1.2B-Instruct/-Thinking und LFM2-24B-A2B steht in der Modellkarte 32k, im GGUF-Header aber `n_ctx_orig = 128.000`. Der Header-Wert entspricht vermutlich der Trainingsbasis, oberhalb von 32k ist mit Qualitätsverlust zu rechnen. LFM2.5-2.6B und LFM2.5-24B-A2B sind offiziell für 131.072 Token freigegeben, LFM2.5-8B-A1B für 128.000.
>
> **llama.cpp-Support:** Alle LFM3-Modelle inklusive Vision, Audio, Omni und d1 laufen laut Liquid ab llama.cpp `b11960` (v0.8.0, 28.10.2026). Audio und Omni unterstützen dort Echtzeit-Sprachdialoge über die `/v1/realtime`-WebSocket-API von `llama serve`. Die d1-Modelle beantworten Fragen über den Endpunkt `/v1/systemone`. Bisher gehen dort nur Ja/Nein-, Auswahl- und Score-Fragen, Extraktion, Schätzungen und Bounding-Boxen fehlen noch. Die NVFP4-GGUF von LFM3-1.7B braucht mindestens `b12088`, ältere Builds laden sie, rechnen aber falsch (für die NVFP4-Datei von LFM3-VL-2B vermutlich ebenso). Die Dateien `QAD-Q4_0` von LFM3-1.7B und -VL-2B sind QAD-Checkpoints (Quantization-Aware Distillation), die den Genauigkeitsverlust von Q4_0 teilweise zurückholen.
>
> **MoE-Effizienz:** LFM2.5-8B-A1B (4 von 32 Experten, ~1,5 B aktiv) und die beiden 24B-A2B-Modelle (4 von 64 Experten, ~2–2,45 B aktiv) laden zwar das volle Gewicht in den VRAM/RAM, rechnen pro Token aber nur mit einem Bruchteil davon. Deshalb bleiben auch CPU-Only-Setups nutzbar. LFM2.5-24B-A2B (Oktober 2026) ersetzt LFM2-24B-A2B als größtes Modell: 36T Token Training, 128k statt 32k Kontext, Reasoning immer aktiv und auf Agenten und Tool Calls trainiert. Liquid schließt die LFM2.5-Reihe damit ab.
>
> **Quellen:** Architektur- und Quant-Größen von LFM2 1.2B, LFM2.5-230M, -1.2B-Instruct/-Thinking, -2.6B, -8B-A1B, LFM2-24B-A2B und LFM3-1.7B (Q8_0: 1,72 GB, `n_ctx_orig = 262.144`) stammen aus lokal gecachten GGUF-Headern (models_cache.json), Thinking-/MCP-Erkennung aus den GGUF-Chat-Template-Metadaten. Die übrigen GGUF-Größen (LFM3-Varianten, d1, LFM2.5-24B-A2B, LFM2.5-VL-3B, DSpark) sind die Dateigrößen der offiziellen LiquidAI-Repos auf Hugging Face. Layer-Aufteilung und KV-Heads kommen aus den config.json-Dateien, Kontextfenster, Parameterzahlen und Lizenz aus den Modellkarten und der LICENSE-Datei auf Hugging Face, LFM3-Details aus dem Release-Blog (liquid.ai/blog/lfm3).
