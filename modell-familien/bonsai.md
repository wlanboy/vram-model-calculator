# Bonsai

*PrismML · Apache 2.0 · 1-Bit & Ternär-Quantisierung · Dense (Basis: Qwen3, Qwen3.5, Qwen 3.6, Qwen3.8) · Bonsai 2 seit 09/2026 · Bonsai 2.5 seit 11/2026 · Edge/On-Device-Fokus · Stand Dezember 2026*

**Merkmale:** qwen3 · qwen35 (27B, Bonsai 2) · 1-bit (Q1_0) · Ternär (Q2_0 · PQ2_0 · PTQ1_0) · GatedDeltaNet (27B, Bonsai 2) · Thinking Mode · Function Calling · Vision (27B, Bonsai 2) · YaRN 4× (1.7B–8B)

## Architektur & Parameter – Bonsai (1. Generation, März–Juli 2026)

### Bonsai 1.7B (Dense)

- **Parameter gesamt:** 1.7 B
- **Architektur:** Dense
- **Layer:** 28
- **Kontextfenster:** 8.192 → 32.768 (YaRN 4×)
- **Attention:** Standard (GQA, 8 KV-Heads)
- **Modalitäten:** Text
- **Lizenz:** Apache 2.0

### Bonsai 4B (Dense)

- **Parameter gesamt:** ~4 B
- **Architektur:** Dense
- **Layer:** 36
- **Kontextfenster:** 8.192 → 32.768 (YaRN 4×)
- **Attention:** Standard (GQA, 8 KV-Heads)
- **Modalitäten:** Text
- **Lizenz:** Apache 2.0

### Bonsai 8B (Dense)

- **Parameter gesamt:** 8.2 B
- **Architektur:** Dense
- **Layer:** 36
- **Kontextfenster:** 16.384 → 65.536 (YaRN 4×)
- **Attention:** Standard (GQA, 8 KV-Heads)
- **Modalitäten:** Text
- **Lizenz:** Apache 2.0

### Bonsai 27B (Dense, Vision, Flagship)

- **Parameter gesamt:** 27 B
- **Architektur:** Dense · Hybrid (Basis: Qwen 3.6 27B)
- **Layer:** 64 (48 GatedDeltaNet + 16 Full-Attn)
- **Kontextfenster:** 262.144 Token
- **Attention:** Hybrid (4 KV-Heads, Head-Dim 256)
- **Vision-Tower:** ~0,87 GiB BF16 · ~0,59 GiB Q8_0
- **Draft-Modell:** DSpark (Q4_1, ~1,7–1,8 GB)
- **Modalitäten:** Text · Bild → Text
- **Lizenz:** Apache 2.0

## Architektur & Parameter – Bonsai 2 und 2.5 (September–November 2026, nur ternär)

### Ternary Bonsai 2 2B (Dense, Vision)

- **Parameter:** ~1,88 B + 0,33 B Vision
- **Architektur:** Dense · Hybrid (Basis: Qwen3.5 2B)
- **Layer:** 24 (18 GatedDeltaNet + 6 Full-Attn)
- **Kontextfenster:** 262.144 Token
- **Attention:** Hybrid (2 KV-Heads, Head-Dim 256)
- **Vision-Tower:** ~0,34 GiB Q8_0 · ~0,63 GiB BF16
- **Draft-Modell:** keins
- **Lizenz:** Apache 2.0

### Ternary Bonsai 2 4B (Dense, Vision)

- **Parameter:** ~4,21 B + 0,33 B Vision
- **Architektur:** Dense · Hybrid (Basis: Qwen3.5 4B)
- **Layer:** 32 (24 GatedDeltaNet + 8 Full-Attn)
- **Kontextfenster:** 262.144 Token
- **Attention:** Hybrid (4 KV-Heads, Head-Dim 256)
- **Vision-Tower:** ~0,34 GiB Q8_0 · ~0,63 GiB BF16
- **Draft-Modell:** MTP-Variante (1,19 GB) · DFlash2
- **Lizenz:** Apache 2.0

### Ternary Bonsai 2 9B (Dense, Vision)

- **Parameter:** ~8,95 B + 0,46 B Vision
- **Architektur:** Dense · Hybrid (Basis: Qwen3.5 9B)
- **Layer:** 32 (24 GatedDeltaNet + 8 Full-Attn)
- **Kontextfenster:** 262.144 Token
- **Attention:** Hybrid (4 KV-Heads, Head-Dim 256)
- **Vision-Tower:** ~0,58 GiB Q8_0 · ~0,86 GiB BF16
- **Draft-Modell:** MTP-Variante (2,49 GB) · DFlash2
- **Lizenz:** Apache 2.0

### Ternary Bonsai 2 27B (Dense, Vision, Flagship)

- **Parameter:** 27,36 B (24,35 B Backbone + 2,54 B Embed/Head + 0,46 B Vision)
- **Architektur:** Dense · Hybrid (Basis: Qwen3.8 27B)
- **Layer:** 64 (48 GatedDeltaNet + 16 Full-Attn)
- **Kontextfenster:** 262.144 Token
- **Attention:** Hybrid (4 KV-Heads, Head-Dim 256)
- **Vision-Tower:** ~0,59 GiB Q8_0 · ~0,87 GiB BF16
- **Qualität:** 98,2 % von Qwen3.8 27B FP16 (lt. PrismML)
- **Lizenz:** Apache 2.0

### Ternary Bonsai 2.5 27B (Dense, Vision, Agentic)

- **Parameter:** 27,36 B (24,35 B Backbone + 2,54 B Embed/Head + 0,47 B Vision)
- **Architektur:** Dense · Hybrid (Basis: Qwen3.8 27B), unverändert gegenüber Bonsai 2
- **Layer:** 64 (48 GatedDeltaNet + 16 Full-Attn)
- **Kontextfenster:** 262.144 Token
- **Attention:** Hybrid (4 KV-Heads, Head-Dim 256)
- **Vision-Tower:** ~0,59 GiB Q8_0 · ~0,87 GiB BF16
- **Draft-Modell:** MTP-Kopf in den `-mtp`-Dateien (Decode 1,5–1,8× schneller auf NVIDIA)
- **Fokus:** Agentic Coding und Tool Calling; Reasoning-Stufen `xhigh` (Standard) und `medium`
- **Qualität:** Tool Calling 77,2 vs. 77,7 (FP16); SWE-bench Verified 75,6 (Bonsai 2: 60,8); Gesamt 82,1 vs. 84,3 (16 Benchmarks, lt. PrismML)
- **Lizenz:** Apache 2.0

## VRAM-Kompatibilität (native 1-bit- / Ternär-Gewichte, Basiskontext; Bonsai 2/2.5 mit 32k Kontext)

| Modell | Typ | Größe<br>v1: 1-bit / Ternär<br>v2: PTQ1_0 / PQ2_0 / Q2_0 | 6 GB VRAM (z. B. NVIDIA A2000) | 12 GB VRAM (z. B. RTX 3060 Ti) | 16 GB VRAM (z. B. RTX 4060 Ti) | 24 GB VRAM (z. B. RTX 3090 / 4090) | CPU · 16 GB RAM (z. B. Ryzen 7 (AM4)) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bonsai 1.7B | Dense | ~0,23 / ~0,43 GB | **Ultra-Leicht**: Verschwindend kleiner Fußabdruck; massig Puffer | **Ultra-Leicht**: Praktisch kostenlos in VRAM | **Ultra-Leicht**: Dutzende parallele Instanzen möglich | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Sehr gut**: Zielplattform: Wearables/Smart Glasses – auch ohne GPU flott |
| Bonsai 4B | Dense | ~0,53 / ~1,0 GB | **Ultra-Leicht**: Passt mehrfach parallel in 6 GB | **Ultra-Leicht**: Kaum messbarer VRAM-Verbrauch | **Ultra-Leicht**: Viel Reserve für langen Kontext | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Sehr gut**: Für Edge-Geräte mit wenig RAM ausgelegt |
| Bonsai 8B | Dense | ~1,08 / ~2,03–2,25 GB | **Komfortabel**: Auch Ternär-Variante passt locker | **Sehr komfortabel**: Reserve für 65k Kontext | **Sehr komfortabel**: Volle YaRN-Kontextlänge nutzbar | **Ultra-Leicht**: Massig Platz für Parallel-Sessions | **Gut nutzbar**: Bis zu ~368 Tok/Sek lt. PrismML (Referenzsystem) |
| Bonsai 27B | Dense Vision | ~4,4 / ~7,5 GB*<br>(inkl. ~0,87 GiB BF16-Vision-Tower) | **Nur 1-bit knapp**: 1-bit passt (~4,4 GB); Ternär (~7,5 GB) läuft über | **Komfortabel**: Beide Varianten passen; Reserve für KV-Cache | **Sehr komfortabel**: Viel Platz für Bild-Input + langen Kontext | **Sehr komfortabel**: Vergleichsweise winzig für ein 27B-Modell | **Gut nutzbar**: Selbst Ternär passt komplett in 16 GB RAM |
| Ternary Bonsai 2 2B | Dense Vision | ~0,40 / ~0,48 / ~0,51 GB<br>(+ ~0,34 GiB Q8_0-Vision-Tower) | **Ultra-Leicht**: Selbst volle 262k passen (~4,1 GB inkl. Vision) | **Ultra-Leicht**: Praktisch kostenlos in VRAM | **Ultra-Leicht**: Mehrere Instanzen mit vollem Kontext | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Sehr gut**: Für Smartphones und Smart Glasses gebaut; lt. PrismML bis 120 Tok/s auf dem iPhone 18 Pro Max |
| Ternary Bonsai 2 4B | Dense Vision | ~0,88 / ~1,07 / ~1,13 GB<br>(+ ~0,34 GiB Q8_0-Vision-Tower) | **Komfortabel**: Mit Vision bis ~64k Kontext (~3,8 GB) | **Sehr komfortabel**: Volle 262k passen (~9,8 GB) | **Ultra-Leicht**: Volle Kontextlänge mit Reserve | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Sehr gut**: Unter 1,5 GB inkl. Vision bei kurzem Kontext |
| Ternary Bonsai 2 9B | Dense Vision | ~1,86 / ~2,25 / ~2,38 GB<br>(+ ~0,58 GiB Q8_0-Vision-Tower) | **Komfortabel**: PQ2_0 + Vision + 32k ≈ 4,3 GB | **Sehr komfortabel**: 128k problemlos; volle 262k knapp (~11,3 GB) | **Sehr komfortabel**: Volle 262k inkl. Vision | **Ultra-Leicht**: Platz für MTP- oder DFlash2-Drafter | **Gut nutzbar**: Lt. PrismML bis 124 Tok/s (RTX 4090 / M5 Pro); keine CPU-Messwerte veröffentlicht |
| Ternary Bonsai 2 27B | Dense Vision | ~5,5 / ~6,7 / ~7,1 GB<br>(+ ~0,59 GiB Q8_0-Vision-Tower) | **Passt nicht**: Schon PTQ1_0 plus Compute-Puffer sprengt 6 GB; nur Teil-Offload | **Komfortabel**: PQ2_0 + Vision + 32k ≈ 10 GB; PTQ1_0 bis ~64k | **Sehr komfortabel**: PTQ1_0 + Vision bis ~128k (~14,8 GB) | **Sehr komfortabel**: Volle 262k nur mit PTQ1_0 (~22,8 GB) oder q8_0-KV; lt. PrismML 81–91 Tok/s auf RTX 4090 | **Läuft, aber langsam**: PTQ1_0 + 32k ≈ 8 GB RAM; Tempo nicht gemessen (Schätzung: einstellig auf DDR4) |
| Ternary Bonsai 2.5 27B | Dense Vision | ~5,6 / ~6,8 / ~7,1 GB<br>(+ ~0,59 GiB Q8_0-Vision-Tower; MTP-Dateien ~0,2 GB größer) | **Passt nicht**: Schon PTQ1_0 plus Compute-Puffer sprengt 6 GB; nur Teil-Offload | **Komfortabel**: PQ2_0 + Vision + 32k ≈ 10 GB; PTQ1_0 bis ~64k | **Sehr komfortabel**: PTQ1_0 + Vision bis ~128k (~14,8 GB) | **Sehr komfortabel**: Volle 262k nur mit PTQ1_0 (~22,8 GB) oder q8_0-KV; lt. PrismML ~112 Tok/s ohne, ~204 Tok/s mit MTP auf RTX 4090 | **Läuft, aber langsam**: PTQ1_0 + 32k ≈ 8 GB RAM; Tempo nicht gemessen (Schätzung: einstellig auf DDR4) |

*Ternär-Größe des 27B (v1): Im Cache liegt keine Ternär-27B-Backbone-Datei (die "dspark"-Datei im gleichen Ordner ist der DSpark-Drafter für Speculative Decoding, ein 6-Layer-Modell). Laut Dateiliste auf Hugging Face ist `Ternary-Bonsai-27B-PQ2_0.gguf` 7.165.121.600 Byte groß (~6,67 GiB), dazu ~0,87 GiB BF16-Vision-Tower. Die frühere Hochrechnung (~6,65 GB) lag damit fast richtig. Bonsai 2: Dateigrößen aus den Hugging-Face-Dateilisten, umgerechnet in GiB. Die Belegung pro Zeile rechnet Gewichte (PQ2_0, sofern nicht anders genannt) + Q8_0-Vision-Tower + fp16-KV-Cache + rekurrenten GatedDeltaNet-Zustand + Compute-Puffer (27B: ~0,5 GB aus dem Cache-Eintrag des v1-27B; 2B–9B: ~0,3–0,4 GB geschätzt).

## KV-Cache-Wachstum (fp16-Cache, aus GGUF-Metadaten bzw. Bonsai 2 aus der config.json der Qwen-Basis berechnet)

| Modell | Basis (nativ) | KV @ nativ | Max (YaRN 4×) | KV @ Max | Hinweis |
| --- | --- | --- | --- | --- | --- |
| Bonsai 1.7B | 8k | ~0,9 GB | 32k | ~3,5 GB | Standard-Attention – KV-Cache wächst linear und übersteigt bei 32k das Modellgewicht deutlich |
| Bonsai 4B | 8k | ~1,1 GB | 32k | ~4,5 GB | Gleiche KV-Geometrie wie 8B (36 Layer, 8 KV-Heads, Head-Dim 128). Die früher genannte Head-Dim 80 war ein Rechenfehler (n_embd/n_heads statt des expliziten Head-Dim im GGUF) |
| Bonsai 8B | 16k | ~2,3 GB | 65k | ~9,0 GB | Bei voller YaRN-Kontextlänge übersteigt der KV-Cache das (1-bit-)Gewicht um ein Vielfaches |
| Bonsai 27B | 262k | ~16 GB | — | — | Kein YaRN nötig. Nur 16 der 64 Layer haben einen KV-Cache (4 KV-Heads, Head-Dim 256 → 64 KiB pro Token), die 48 GatedDeltaNet-Layer halten einen festen Zustand von ~0,16 GB. Bei 32k sind es ~2 GB, bei 262k ~16 GB und damit gut das Vierfache des 1-bit-Gewichts. Die frühere Angabe ~32 GB beruhte auf einer geschätzten Head-Dim und Standard-Attention in allen Layern |
| Ternary Bonsai 2 2B | 262k | ~3,0 GB | — | — | 6 Full-Attn-Layer mit nur 2 KV-Heads (12 KiB pro Token): ~0,4 GB bei 32k, dazu ~20 MB rekurrenter Zustand |
| Ternary Bonsai 2 4B | 262k | ~8,0 GB | — | — | 8 Full-Attn-Layer, 4 KV-Heads (32 KiB pro Token): ~1 GB bei 32k, dazu ~50 MB rekurrenter Zustand |
| Ternary Bonsai 2 9B | 262k | ~8,0 GB | — | — | Gleiche KV-Geometrie wie 4B, also derselbe Cache: ~1 GB bei 32k. Bei 262k ist der Cache gut dreimal so groß wie das Gewicht |
| Ternary Bonsai 2 27B | 262k | ~16 GB | — | — | Architektur wie Bonsai 27B v1 (Qwen3.8 27B hat dieselbe Layer- und KV-Geometrie wie Qwen 3.6 27B): ~2 GB bei 32k, ~16 GB bei 262k, dazu ~0,16 GB rekurrenter Zustand |
| Ternary Bonsai 2.5 27B | 262k | ~16 GB | — | — | Gleiche Architektur wie Ternary Bonsai 2 27B: ~2 GB bei 32k, ~16 GB bei 262k, dazu ~0,16 GB rekurrenter Zustand |

## Fähigkeiten & Features

| Modell | Text | Bild | Thinking | Function Calling | Formate | Kontext (nativ → YaRN) |
| --- | --- | --- | --- | --- | --- | --- |
| Bonsai 1.7B | ✅ | ❌ | ✅ | ✅ | GGUF · MLX | 8k → 32k |
| Bonsai 4B | ✅ | ❌ | ✅ | ✅ | GGUF · MLX | 8k → 32k |
| Bonsai 8B | ✅ | ❌ | ✅ | ✅ | GGUF · MLX | 16k → 65k |
| Bonsai 27B | ✅ | ✅ | ✅ | ✅ | GGUF · MLX | 262k (fix) |
| Ternary Bonsai 2 2B / 4B / 9B | ✅ | ✅ | ✅ | ✅ | GGUF · MLX (2-bit) | 262k (fix) |
| Ternary Bonsai 2 27B | ✅ | ✅ | ✅ | ✅ | GGUF · MLX (2-bit) | 262k (fix) |
| Ternary Bonsai 2.5 27B | ✅ | ✅ | ✅ | ✅ | GGUF · MLX (2-bit, nur Text) | 262k (fix) |

> **PrismML & Bonsai:** Bonsai ist eine Familie extrem quantisierter Modelle von PrismML, alle auf Qwen-Basis. Die erste Generation (März bis Juli 2026) nutzt Qwen3 für 1.7B/4B/8B (GGUF-Kennung `qwen3`) und **Qwen 3.6 27B** für das 27B (`qwen35`, laut `base_model` auf Hugging Face). **Bonsai 2** gibt es nur ternär: Ternary Bonsai 2 27B (17.09.2026) basiert auf **Qwen3.8 27B**, die kleinen Modelle 2B/4B/9B (15.10.2026) auf Qwen3.5 2B/4B/9B. **Ternary Bonsai 2.5 27B** (24.11.2026) ist ein Agentic-Update des 27B auf derselben Qwen3.8-Basis und im selben Format, trainiert für lange, werkzeuggetriebene Aufgaben. Alle Bonsai-2-Modelle nehmen Bilder als Eingabe. Zielgruppe sind Laptops, Smartphones und Smart Glasses mit vollständig lokaler Inferenz.
>
> **1-bit vs. Ternär:** *1-bit (Q1_0)* begrenzt alle Gewichte (Embeddings, Attention, MLPs, LM-Head) auf {−1, +1}. Das ergibt den kleinsten Fußabdruck, beim 27B-Backbone ~3,5 GiB statt ~54 GB in FP16. *Ternär* erlaubt zusätzlich 0 als Gewichtswert. Die Dateien sind bei der ersten Generation ca. 88 % größer (gemessen bei 1.7B/4B/8B), liefern laut PrismML aber messbar höhere Ausgabequalität. Die Vision-Tower liegen als eigene mmproj-Dateien vor (Q8_0 empfohlen, BF16 als Referenz) und werden nur bei Bild-Input geladen.
>
> **Bonsai-2-Formate:** PrismML veröffentlicht jedes Bonsai-2-Modell in drei Packungen. `PTQ1_0` packt die Trits dicht (~1,75–1,83 Bit/Gewicht, kleinste Datei), `PQ2_0` legt jedes Trit in einen 2-Bit-Slot (~2,13–2,20 Bit/Gewicht) und `Q2_0` nutzt den 2-Bit-Standardtyp von llama.cpp (~2,25–2,33 Bit/Gewicht). Auf dem RTX 4090 dekodiert PTQ1_0 beim 27B schneller (91 statt 81 Tok/s), auf H100 und Blackwell-Karten PQ2_0. Für 27B nennt PrismML 98,2 % des Benchmark-Durchschnitts von Qwen3.8 27B FP16. Die Modellkarte rechnet mit 14 Benchmarks (84,78 vs. 86,32), die News-Meldung mit 20 Benchmarks (83,9 vs. 85,4). Für 2B/4B/9B veröffentlicht PrismML keine Einzelwerte, nur die Aussage „über 90 %“ bei Vision, Agentic und Wissen. 4B und 9B gibt es zusätzlich als PQ2_0-Datei mit MTP-Kopf und mit einem DFlash2-Drafter für Speculative Decoding. Bonsai 2.5 27B liegt als `PTQ1_0` (5,99 GB), `PQ2_0` (7,25 GB) und `Q2_0` (7,67 GB) vor, jeweils zusätzlich als `-mtp`-Datei (~0,24 GB größer) mit MTP-Draft-Kopf. Laut PrismML steigt SWE-bench Verified von 60,8 auf 75,6 und AppWorld von 51,2 auf 90,5, LiveCodeBench v6 sinkt leicht (83,8 auf 83,0). Das Tool-Calling erreicht im Mittel von fünf Benchmarks 77,2 gegen 77,7 bei FP16. Auf dem RTX 4090 dekodiert PTQ1_0 mit ~112 Tok/s, mit MTP ~204 Tok/s. Die erste Generation des 27B bringt stattdessen einen DSpark-Drafter mit (Q4_1, ~1,7–1,8 GB).
>
> **Wichtig, Runtime-Unterstützung prüfen:** `Q1_0` ist laut bisherigem Stand in llama.cpp gemerged. Das Upstream-Release [b11556](https://github.com/ggml-org/llama.cpp/releases/tag/b11556) (11.10.2026) bringt die Hadamard-Rotation, die Bonsai 2 braucht. Ab diesem Build laufen die `Q2_0`-Dateien von Bonsai 2 in Stock-llama.cpp; für Bonsai 2.5 nennt die Modellkarte die Upstream-PRs (u. a. #29600) als gemerged, `PTQ1_0` ist seit dem 14.12.2026 mit CPU-Kernel gemerged (#29672, enthalten spätestens ab [b13298](https://github.com/ggml-org/llama.cpp/releases/tag/b13298)), der CUDA-Teil (#29676) ist noch offen. Für MLX gibt es ein reines Text-Paket (`Ternary-Bonsai-2.5-27B-mlx-2bit`, ~8,9 GB). Ältere Builds laden sie ohne Warnung und erzeugen nur Unsinn. `PQ2_0` lehnt Upstream als unbekannten Typ ab (kein gemergter PR), ebenso Builds vor #29672 bei `PTQ1_0`. Dafür, für `PTQ1_0` auf der GPU sowie für MTP und DFlash2 braucht es den PrismML-Fork (`PrismML-Eng/llama.cpp`, Branch `prism`). Ob die `PTQ1_0`-Dateien von Bonsai 2.5 mit Stock-llama.cpp auf der CPU vollständig laufen, ist nicht geprüft. Beim Ternary Bonsai 27B der ersten Generation ist `PQ2_0` (Gruppe 128) für den Fork gedacht, für Upstream veröffentlicht PrismML eine eigene Datei `Q2_g64` (7,59 GB). Ob die Q2_0-Dateien der ternären 1.7B/4B/8B in Upstream laufen, ist nicht belegt; die Modellkarten verweisen weiterhin auf den Fork. Läuft eine Datei auf einer Runtime ohne passenden Kernel, lehnt diese sie ab oder entpackt sie still auf höhere Präzision. Die VRAM-Ersparnis geht dann ohne Fehlermeldung verloren.
>
> **KV-Cache:** 1.7B/4B/8B nutzen Standard-Attention, ihr KV-Cache übersteigt bei voller YaRN-Länge das Gewicht um ein Vielfaches. Bonsai 27B und alle Bonsai-2-Modelle erben die Hybrid-Attention ihrer Qwen-Basis: Drei von vier Layern sind GatedDeltaNet-Layer mit festem Zustand, nur jeder vierte Layer legt einen KV-Cache an. Wegen der breiten Köpfe (Head-Dim 256) wächst der Cache trotzdem spürbar, beim 27B auf ~16 GB bei 262k. Für langen Kontext lohnt ein quantisierter KV-Cache (q8_0).
>
> **Bonsai Image 4B** (26.05.2026) ist ein Bildgenerator (Diffusion Transformer) und kein Sprachmodell. Er fehlt deshalb in den Tabellen.
>
> **Quellen:** Werte für 1.7B/4B/8B und das 27B der ersten Generation (Layer, KV-Heads, Head-Dim, rekurrenter Zustand, 1-bit-Dateigröße) stammen aus lokal gecachten GGUF-Headern (models_cache.json). Die Ternär-Größe des 27B (v1) und alle Bonsai-2-/2.5-Dateigrößen stammen aus den Dateilisten der Repos `prism-ml/*-gguf` auf Hugging Face, die Bonsai-2-Architekturdaten aus den Modellkarten und der `config.json` der jeweiligen Qwen-Basis. Release-Daten, Benchmark- und Tempo-Angaben stammen von [prismml.com/news](https://prismml.com/news) und den Modellkarten. Für Bonsai 2 liegen noch keine lokal gescannten GGUF-Header vor.
