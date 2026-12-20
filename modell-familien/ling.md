# Ling / Ring (inclusionAI)

*Ant Group · MIT-Lizenz · Ling 3.x: 128k–256k Kontext (Ling-3.1-flash und 3.2-flash: 1M) · Ling 2.0: 32k nativ, 128k per YaRN · Bailing-MoE, ab Ling 2.5 mit Hybrid-Linear-Attention · Stand Dezember 2026*

**Merkmale:** bailingmoe3 · bailingmoe2 · MoE (Mixture-of-Experts) · Hybrid-Linear (KDA + MLA) · Thinking (Ling 3.x, Ring) · Tool Calling

## Ling 3.x: Hybrid-Linear-MoE (bailingmoe3, in llama.cpp unterstützt)

### Ling-3.0-tiny (MoE, Thinking)

- **Parameter gesamt:** 7,9 B (≈ 1,3 B aktiv)
- **Layer:** 24: 18 KDA + 6 MLA (3:1), 1 Dense-Layer
- **Experten:** 128 geroutet, 8 aktiv + 1 Shared Expert
- **Hidden Size / Heads:** 1536 / 16
- **Kontextfenster:** 128k nativ, 256k per YaRN
- **Vokabular:** 157 184 Token
- **Veröffentlicht:** August 2026
- **Lizenz:** MIT

### Ling-3.0-flash (MoE, Thinking)

- **Parameter gesamt:** 124 B (≈ 5,1 B aktiv)
- **Layer:** 42: 35 KDA + 7 Gated MLA (5:1), 2 Dense-Layer, 1 MTP-Layer
- **Experten:** 512 geroutet, 8 aktiv + 1 Shared Expert (1/64)
- **Hidden Size / Heads:** 2560 / 32
- **Kontextfenster:** 256k (Training 8k → 32k → 256k)
- **Varianten:** -VL (Vision), -Fin (Finanzen), Base-Modelle, FP8/INT4/FP4
- **Veröffentlicht:** August 2026
- **Lizenz:** MIT

### Ling-3.1-flash (MoE, Thinking, Server)

- **Parameter gesamt:** 560 B (≈ 25 B aktiv)
- **Layer:** 72: 63 KDA + 9 Gated MLA (7:1), 4 Dense-Layer, 1 MTP-Layer
- **Experten:** 512 geroutet, 8 aktiv + 1 Shared Expert
- **Hidden Size / Heads:** 4096 / 64
- **Kontextfenster:** 1M laut Modellkarte (config.json: 262 144)
- **Versionen:** Ling-3.1-flash (Okt. 2026), Ling-3.1-flash-1019 (Ende Okt. 2026)
- **Gewichte:** FP8 (E4M3) auf Hugging Face
- **Lizenz:** MIT

### Ling-3.2-air (MoE, Thinking, Vision)

- **Parameter gesamt:** 124 B (≈ 5,5 B aktiv; GGUF 127,5 B inkl. Vision-Encoder und MTP)
- **Layer:** 42: 35 KDA + 7 Gated MLA (5:1), 2 Dense-Layer, 1 MTP-Layer
- **Experten:** 512 geroutet, 8 aktiv + 1 Shared Expert
- **Hidden Size / Heads:** 2560 / 32
- **Kontextfenster:** 256k (config.json: 262 144)
- **Modalitäten:** Text, Bild, Video (mmproj-Datei für llama.cpp)
- **Veröffentlicht:** 23. November 2026
- **Lizenz:** MIT

### Ling-3.2-flash (MoE, Thinking, Vision, Server)

- **Parameter gesamt:** 560 B (≈ 25 B aktiv; Safetensors 573 B inkl. Vision-Encoder)
- **Layer:** 72: 63 KDA + 9 Gated MLA (7:1), 4 Dense-Layer
- **Experten:** 512 geroutet, 8 aktiv + 1 Shared Expert
- **Hidden Size / Heads:** 4096 / 64
- **Kontextfenster:** 1M per YaRN laut Modellkarte (Text-Config: 262 144)
- **Modalitäten:** Text, Bild, Video
- **Gewichte:** FP8 (E4M3) auf Hugging Face, noch kein GGUF gefunden
- **Veröffentlicht:** 7. Dezember 2026
- **Lizenz:** MIT

## Ling / Ring 2.5 und 2.6: Hybrid-Linear (MLA + Lightning, kein llama.cpp-Support)

### Ling-2.6-flash (MoE)

- **Parameter gesamt:** 104 B (≈ 7,4 B aktiv)
- **Layer:** 32, MLA und Lightning Linear Attention im Verhältnis 1:7
- **Experten:** 256 geroutet, 8 aktiv + 1 Shared Expert
- **Typ:** Instruct-Modell ohne langes Thinking
- **Kontextfenster:** 128k nativ, 256k per YaRN
- **Veröffentlicht:** April 2026
- **Lizenz:** MIT

### Ling-2.5-1T / Ling-2.6-1T (MoE, Flagship)

- **Parameter gesamt:** ≈ 1 Billion (≈ 63 B aktiv)
- **Layer:** 80, MLA und Lightning Linear Attention im Verhältnis 1:7
- **Experten:** 256 geroutet, 8 aktiv + 1 Shared Expert
- **Typ:** Instant-Modell („Fast Thinking“, kurze Antworten)
- **Kontextfenster:** 2.5: 256k, per YaRN 1M · 2.6: 256k
- **Veröffentlicht:** 2.5: Februar 2026 · 2.6: April 2026
- **Lizenz:** MIT

### Ring-2.5-1T / Ring-2.6-1T (MoE, Thinking)

- **Parameter gesamt:** ≈ 1 Billion (≈ 63 B aktiv)
- **Basis:** Ling-2.5-Architektur + RL für Reasoning und Agenten-Aufgaben
- **Reasoning-Stufen:** Ring-2.6-1T: „high“ und „xhigh“
- **Kontextfenster:** 128k nativ, 256k per YaRN
- **Veröffentlicht:** 2.5: Februar 2026 · 2.6: Mai 2026
- **Lizenz:** MIT

## Ling / Ring 2.0: klassische Attention (bailingmoe2)

### Ling-mini-2.0 (MoE)

- **Parameter gesamt:** 16 B (≈ 1,4 B aktiv)
- **Aktivierungsrate:** 1/32 (fine-grained Experts)
- **Training:** >20 Billionen Token, gefolgt von Mid-Training/SFT/RL
- **Kontextfenster:** 32k nativ, via YaRN bis 128k
- **Einsatzzweck:** Effizientes Allround-Modell, Leistung vergleichbar mit ~7-8B Dense
- **Lizenz:** MIT

### Ring-mini-2.0 (MoE, Thinking)

- **Parameter gesamt:** 16 B (≈ 1,4 B aktiv)
- **Basis:** Ling-mini-2.0 + RL-Post-Training für langes Chain-of-Thought
- **Fokus:** Mathematik, Code, Logik-Reasoning
- **Kontextfenster:** 32k nativ, via YaRN bis 128k
- **Tool Calling:** Ja
- **Lizenz:** MIT

### Ling-flash-2.0 (MoE)

- **Parameter gesamt:** 100 B (≈ 6,1 B aktiv)
- **Aktivierungsrate:** 1/16 (fine-grained Experts)
- **Architektur:** Ling 2.0, gleiche Familie wie Ling-mini-2.0, hochskaliert
- **Kontextfenster:** 32k nativ, via YaRN bis 128k
- **Einsatzzweck:** Stärkerer Allrounder, mehr Kapazität als Mini bei ~4× aktiven Parametern
- **Lizenz:** MIT

### Ring-flash-2.0 (MoE, Thinking)

- **Parameter gesamt:** 100 B (≈ 6,1 B aktiv)
- **Basis:** Ling-flash-2.0 + RL-Post-Training für langes Chain-of-Thought
- **Fokus:** Mathematik, Code, Logik-Reasoning
- **Kontextfenster:** 32k nativ, via YaRN bis 128k
- **Tool Calling:** Ja
- **Lizenz:** MIT

### Ling-1T (MoE)

- **Parameter gesamt:** ≈ 1 Billion (≈ 51 B aktiv)
- **Architektur:** Ling 2.0 weiter hochskaliert, Evo-CoT-Training
- **Kontextfenster:** 32k nativ, via YaRN bis 128k
- **Einsatzzweck:** Flaggschiff der 2.0-Generation (Oktober 2025), Nachfolger sind Ling-2.5-1T und Ling-2.6-1T
- **Lizenz:** MIT

## VRAM-Kompatibilität (Q4_K_M-Quantisierung, GGUF)

| Modell | Typ | VRAM Q4_K_M | 6 GB VRAM (z. B. NVIDIA A2000) | 12 GB VRAM (z. B. RTX 3060 Ti) | 16 GB VRAM (z. B. RTX 4060 Ti) | 24 GB VRAM (z. B. RTX 3090 / 4090) | CPU · 16 GB RAM (z. B. Ryzen 7 (AM4)) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ling-3.0-tiny | MoE | ~5,4 GB (32k)<br>~6 GB (128k)<br>(Datei 4,8 GB) | **Knapp möglich**: Mit 32k–64k Kontext; 128k füllt die 6 GB vollständig | **Sehr komfortabel**: Auch Q8_0 (8,4 GB) mit 128k Kontext passt | **Sehr komfortabel**: Q8_0 mit 256k Kontext (YaRN) passt | **Sehr komfortabel**: Selbst BF16 (15,8 GB) passt | **Gut nutzbar**: Nur 1,3 B aktive Parameter, daher flotte CPU-Inferenz |
| Ling-mini-2.0 / Ring-mini-2.0 | MoE | ~10 GB | **Nicht möglich**: Schon die Datei (9,9 GB) ist größer als der VRAM | **Knapp möglich**: Passt mit kurzem Kontext; 128k braucht ~5,4 GB KV-Cache zusätzlich | **Komfortabel**: Nur ~1,4 B aktive Parameter → sehr schnelle Inferenz | **Sehr komfortabel**: Platz für die vollen 128k Kontext | **Gut nutzbar**: MoE-Routing hält CPU-Inferenz trotz 16 B Gesamtgröße flott |
| Ling-flash-2.0 / Ring-flash-2.0 | MoE | ~63 GB | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: Braucht Multi-GPU (z. B. 2× 48 GB) oder starkes Offloading | **Nicht möglich**: Sprengt 16 GB RAM deutlich |
| Ling-2.6-flash | MoE | ~66 GB<br>(nur llama.cpp-Fork) | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: Offizielles llama.cpp lädt die Architektur nicht; GGUFs laufen nur im Fork ssweens/llama.cpp-ling-2.6 | **Nicht möglich**: Sprengt 16 GB RAM deutlich |
| Ling-3.0-flash | MoE | ~79 GB (128k)<br>~80 GB (256k)<br>(Datei 77,8 GB) | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: Auch IQ2_XXS (35 GB) ist zu groß | **Nur mit Offloading**: Experten im System-RAM (--n-cpu-moe), Attention und KV-Cache auf der GPU; braucht ≥ 96 GB RAM. Mit 5,1 B aktiven Parametern bleibt das brauchbar schnell | **Nicht möglich**: Sprengt 16 GB RAM deutlich |
| Ling-3.2-air | MoE | ~82 GB (128k)<br>~83 GB (256k)<br>(Datei 80,4 GB) | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: Auch IQ2_XXS (38,4 GB) ist zu groß | **Nur mit Offloading**: Experten im System-RAM (--n-cpu-moe), Attention und KV-Cache auf der GPU; braucht ≥ 96 GB RAM. Mit 5,5 B aktiven Parametern bleibt das brauchbar schnell | **Nicht möglich**: Sprengt 16 GB RAM deutlich |
| Ling-3.1-flash / -1019 / 3.2-flash | MoE | ~362 GB (256k)<br>~370 GB (1M)<br>(Datei 3.1: 358 GB; 3.2: Schätzung ~365 GB, kein GGUF gefunden) | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: Nur Multi-GPU-Server oder Workstation mit ≥ 384 GB RAM | **Nicht möglich**: — |
| Ling-1T | MoE | ~610 GB<br>(Datei 608 GB) | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: Nur Multi-GPU-Cluster (Datacenter-Klasse) | **Nicht möglich**: — |
| Ling- / Ring-2.5-1T, -2.6-1T | MoE | ~620 GB<br>(Schätzung, kein GGUF) | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: — | **Nicht möglich**: llama.cpp unterstützt die Architektur nicht; Betrieb nur mit SGLang/vLLM auf Datacenter-GPUs | **Nicht möglich**: — |

## KV-Cache je Kontextlänge (f16, llama.cpp)

| Modell | Attention-Layer mit KV-Cache | je Token | 32k | 128k | 256k | 1M |
| --- | --- | --- | --- | --- | --- | --- |
| Ling-mini-2.0 | 20 GQA (4 KV-Heads) | 40 KiB | ~1,3 GB | ~5,4 GB | — | — |
| Ling-flash-2.0 | 32 GQA (4 KV-Heads) | 64 KiB | ~2,1 GB | ~8,6 GB | — | — |
| Ling-3.0-tiny | 6 MLA von 24 | 6,75 KiB | ~0,2 GB | ~0,9 GB | ~1,8 GB | — |
| Ling-3.0-flash | 7 MLA von 42 | 7,9 KiB | ~0,3 GB | ~1,1 GB | ~2,1 GB | — |
| Ling-3.1-flash | 9 MLA von 72 | 10,1 KiB | ~0,3 GB | ~1,4 GB | ~2,7 GB | ~10,9 GB |
| Ling-3.2-air | 7 MLA von 42 | 7,9 KiB | ~0,3 GB | ~1,1 GB | ~2,1 GB | — |
| Ling-3.2-flash | 9 MLA von 72 | 10,1 KiB | ~0,3 GB | ~1,4 GB | ~2,7 GB | ~10,9 GB |

## Fähigkeiten & Features

| Modell | Text | Thinking | Tool Calling | MoE | Kontext | Aktive Parameter |
| --- | --- | --- | --- | --- | --- | --- |
| Ling-3.0-tiny | ✅ | ✅ | ✅ | ✅ | 128k (256k YaRN) | ≈ 1,3 B |
| Ling-3.0-flash | ✅ | ✅ | ✅ | ✅ | 256k | ≈ 5,1 B |
| Ling-3.1-flash | ✅ | ✅ | ✅ | ✅ | 1M | ≈ 25 B |
| Ling-3.2-air | ✅ | ✅ | ✅ | ✅ | 256k | ≈ 5,5 B |
| Ling-3.2-flash | ✅ | ✅ | ✅ | ✅ | 1M (YaRN) | ≈ 25 B |
| Ling-2.6-flash | ✅ | ❌ | ✅ | ✅ | 128k (256k YaRN) | ≈ 7,4 B |
| Ling-2.5-1T / Ling-2.6-1T | ✅ | ❌ | ✅ | ✅ | 256k (2.5: 1M YaRN) | ≈ 63 B |
| Ring-2.5-1T / Ring-2.6-1T | ✅ | ✅ | ✅ | ✅ | 128k (256k YaRN) | ≈ 63 B |
| Ling-mini-2.0 | ✅ | ❌ | ✅ | ✅ | 32k (128k YaRN) | ≈ 1,4 B |
| Ring-mini-2.0 | ✅ | ✅ | ✅ | ✅ | 32k (128k YaRN) | ≈ 1,4 B |
| Ling-flash-2.0 | ✅ | ❌ | ✅ | ✅ | 32k (128k YaRN) | ≈ 6,1 B |
| Ring-flash-2.0 | ✅ | ✅ | ✅ | ✅ | 32k (128k YaRN) | ≈ 6,1 B |
| Ling-1T | ✅ | ❌ | ✅ | ✅ | 32k (128k YaRN) | ≈ 51 B |

> **Ling / Ring (inclusionAI, Ant Group):** "inclusionAI" ist die Open-Source-Organisation von Ant Group (Alibaba-Finanztochter) auf Hugging Face. Bis Version 2.6 trennt die Familie zwei Linien: **Ling** sind Instruct-Modelle ohne langes Chain-of-Thought, **Ring** sind dieselben Basismodelle mit zusätzlichem RL-Post-Training für Reasoning. Ab **Ling 3.0** gibt es keine eigenen Ring-Modelle mehr. Die Ling-3.x-Modelle sind Hybrid-Reasoning-Modelle, Thinking ist standardmäßig an und lässt sich pro Anfrage mit `enable_thinking: false` abschalten.
>
> **Drei Architektur-Generationen:** Ling 2.0 nutzt feingranulare Experten mit GQA-Attention in jedem Layer (llama.cpp-Architektur `bailingmoe2`). Ling 2.5 und 2.6 ersetzen per Weitertraining 7 von 8 Attention-Layern durch Lightning Linear Attention und den Rest durch MLA. Für diese Architektur (`BailingMoeV2_5`) gibt es in llama.cpp (Stand Dezember 2026) keinen Support. Ling 3.0 ist von Beginn des Pretrainings an hybrid und kombiniert Kimi Delta Attention (KDA) mit Gated MLA. Ling 3.2 (air und flash, seit November/Dezember 2026) behält diese Architektur und ist multimodal (Text, Bild, Video). llama.cpp unterstützt diese Architektur seit August 2026 als `bailingmoe3` (PR #26608), dazu kamen ein eigener Chat-Parser (PR #28682) und Vision-Support für Ling-3.0-flash-VL (PR #29151). Offen ist das Issue #33079: Die Ling-3.x-VL-GGUFs (u. a. Ling-3.2-air) rotieren laut Report RoPE mit falschen Kanalpaaren und geraten nach etwa 5–15k Token Kontext in Wiederholungsschleifen. Der Report ist ein Nutzerbericht, bestätigt oder behoben ist er nicht.
>
> **Weniger KV-Cache:** Nur die MLA-Layer legen einen KV-Cache an. Bei MLA speichert llama.cpp je Token und Layer 576 Werte (kv_lora_rank 512 + 64 RoPE-Dimensionen), in f16 also 1 152 Byte. Die KDA-Layer halten einen festen rekurrenten Zustand, der nicht mit dem Kontext wächst (Ling-3.0-tiny ~20 MB, Ling-3.0-flash ~75 MB, Ling-3.1-flash und 3.2-flash ~265 MB). Ling-3.0-tiny braucht für 128k Kontext deshalb nur ~0,9 GB KV-Cache, Ling-mini-2.0 mit GQA dagegen ~5,4 GB.
>
> **Empfehlung für Consumer-Hardware:** **Ling-3.0-tiny** löst Ling-mini-2.0 als Einstieg ab. Die Q4_K_M-Datei ist mit 4,8 GB halb so groß, der Kontext reicht nativ bis 128k, und das Modell beherrscht Thinking und Tool Calling. Auf 12–16 GB VRAM lohnt sich Q8_0 (8,4 GB). **Ling-3.0-flash** ist die erste Ling-Stufe, die auf einer 24-GB-Karte mit Experten-Offloading in den System-RAM sinnvoll läuft, braucht dafür aber 96 GB RAM oder mehr. **Ling-3.2-air** ist der Nachfolger von Ling-3.0-flash mit gleichem Aufbau (80,4 GB Q4_K_M, 5,5 B aktiv), zusätzlich mit Bild- und Videoeingabe und MTP für spekulatives Dekodieren (`--spec-type draft-mtp`). Ling-3.1-flash, Ling-3.2-flash und alle 1T-Modelle sind Servermodelle.
>
> **Hinweis zu den Zahlen:** Die VRAM-Werte sind die Q4_K_M-Dateigrößen von bartowski (Ling 3.x, Ling-flash-2.0, Ling-1T), inclusionAI (Ling-mini-2.0) und ssweens (Ling-2.6-flash) plus KV-Cache und Compute-Buffer. Für Ling-3.0-tiny stammen Dateigröße und Compute-Buffer (~0,3 GB) aus einer lokal gescannten GGUF. Für Ling-/Ring-2.5/2.6-1T gibt es kein GGUF, der Wert ist aus der Parameterzahl hochgerechnet. Ling-3.1-flash nennt in der Modellkarte 1M Kontext, die config.json gibt aber nur 262 144 Positionen an. Ob 1M in llama.cpp ohne zusätzliche RoPE-Einstellungen funktioniert, ist nicht geprüft. Architekturdaten, Kontextlängen und Lizenzen stammen aus den Modellkarten und config.json-Dateien der inclusionAI-Organisation auf Hugging Face (Stand Dezember 2026). Die Dateigröße von Ling-3.2-air stammt von bartowski (Release b12600), der VRAM-Wert ist Datei plus KV-Cache plus ca. 0,1 GB Compute-Buffer geschätzt. Für Ling-3.2-flash gibt es von inclusionAI und bartowski kein GGUF. Seit Dezember 2026 liegen Community-GGUFs vor (z. B. Xylolabs/Ling-3.2-flash-GGUF, Q4_K_M in 8 Teilen mit zusammen rund 346 GB). Der Tabellenwert bleibt die Hochrechnung aus Ling-3.1-flash und ist nicht gegen diese Dateien geprüft.
