# NVIDIA Nemotron

*NVIDIA · NVIDIA Nemotron Open Model License (Nano, Super) bzw. OpenMDW-1.1 (Ultra, Bolt, Dory, Decision) · Hybrid Mamba-2 + Transformer, ab Nemotron 3 mit MoE · bis 1 Mio. Token Kontext · Reasoning schaltbar · Stand Dezember 2026*

**Merkmale:** nemotron_h · nemotron_h_moe · gemma4 (Bolt) · dory (Looped) · Thinking Mode · Function Calling · Omni (Text · Bild · Video · Audio)

## Nemotron 3: Architektur & Parameter

### Nemotron 3 Nano 30B-A3B (MoE)

- **Parameter gesamt:** ~30 B (Dateiliste auf Hugging Face: 32 B)
- **Aktive Parameter:** ~3,5 B
- **Layer:** 52 (23 Mamba-2 · 23 MoE · 6 Attention)
- **Experten:** 6 aktiv / 128 geroutete, dazu 1 geteilter
- **Attention:** GQA, 2 KV-Heads, head_dim 128
- **Kontextfenster:** 1 Mio. Token (Standard-Konfiguration 256k)
- **KV-Cache (f16):** 6 KiB/Token → 0,75 GB @128k · 1,5 GB @256k · 6 GB @1M
- **Release:** 15.12.2025
- **Lizenz:** NVIDIA Nemotron Open Model License (kommerziell erlaubt)

### Nemotron 3 Super 120B-A12B (MoE)

- **Parameter gesamt:** 120 B (HF-Dateiliste: 124 B)
- **Aktive Parameter:** 12 B
- **Architektur:** Hybrid Mamba-2 + LatentMoE + Attention, Multi-Token-Prediction (MTP)
- **LatentMoE:** Token wird fürs Expert-Routing in einen kleineren latenten Raum projiziert
- **Kontextfenster:** 1 Mio. Token (Standard-Konfiguration 256k)
- **Training:** Pretraining in NVFP4
- **Hardware (BF16):** mindestens 8× H100 80 GB; NVFP4-Variante für eine B200 oder DGX Spark
- **Release:** 11.03.2026
- **Lizenz:** NVIDIA Nemotron Open Model License

### Nemotron 3 Ultra 550B-A55B (MoE)

- **Parameter gesamt:** 550 B
- **Aktive Parameter:** 55 B
- **Architektur:** Hybrid Mamba-2 + LatentMoE + Attention, MTP
- **Kontextfenster:** 1 Mio. Token (vLLM/SGLang-Standard 256k)
- **Format:** NVFP4-Checkpoint (Safetensors); GGUF nicht geprüft
- **Hardware (Minimum):** 4× B200/GB200/B300/GB300 oder 8× H100
- **Release:** 04.06.2026
- **Lizenz:** OpenMDW-1.1 (kommerziell und nicht-kommerziell erlaubt)

### Nemotron 3 Nano Omni 30B-A3B (MoE)

- **Parameter:** 30 B gesamt, ~3 B aktiv
- **Basis:** Nano-30B-A3B-Hybrid (Mamba-Transformer-MoE)
- **Encoder:** Vision: C-RADIOv4-H mit Conv3D und Efficient Video Sampling · Audio: Parakeet
- **Eingabe:** Text · Bild · Video · Audio · Dokumente · GUI-Screenshots
- **Ausgabe:** Text
- **Kontextfenster:** 256k Token
- **Release:** 28.04.2026 (BF16, FP8, NVFP4)
- **GGUF:** nicht geprüft

## Kleine Varianten & Nemotron Labs

### Nemotron 3 Nano 4B (Dense)

- **Parameter gesamt:** 3,97 B
- **Architektur:** Hybrid Mamba-2 + MLP + Attention (nemotron_h)
- **Layer:** 42 (21 Mamba-2 · 17 MLP · 4 Attention)
- **Attention:** 40 Heads / 8 KV-Heads (GQA), head_dim 128
- **Kontextfenster:** 262k Token (GGUF-Header: 1 Mio.)
- **KV-Cache (f16):** 16 KiB/Token → 2 GB @128k · 4 GB @262k; dazu ~81 MB Mamba-State
- **Herkunft:** Komprimiert aus Nemotron-Nano-9B-v2 mit dem Nemotron-Elastic-Framework
- **Release:** 16.03.2026
- **Lizenz:** NVIDIA Nemotron Open Model License

### Nemotron Labs 3 Elastic 30B-A3B (MoE)

- **Konzept:** Ein Checkpoint mit drei verschachtelten Größen: 30 B, 23 B und 12 B (geteilter Parameterraum)
- **Architektur:** Mamba-2-Transformer-Hybrid-MoE, 52 Layer
- **Checkpoints:** BF16 (58,9 GB), FP8, NVFP4 (per Quantization-Aware Distillation)
- **Extraktion:** 23B und 12B lassen sich zero-shot aus dem Checkpoint herausschneiden
- **Release:** 07.05.2026

### Elastic 12B-A2B (Community-Extrakt) (MoE)

- **Herkunft:** 12B-Teilmodell des Elastic-30B-A3B, von der Community extrahiert, nicht von NVIDIA veröffentlicht
- **Layer:** 52 (23 Mamba-2 · 6 Attention · Rest MoE)
- **Experten:** 6 aktiv / 128 (n_ff 960)
- **Aktive Parameter:** ~2 B laut Namen, von NVIDIA nicht angegeben
- **Attention:** 32 Heads / 2 KV-Heads, head_dim 128
- **KV-Cache (f16):** 6 KiB/Token → 0,75 GB @128k
- **Kontextfenster:** GGUF-Header: 1 Mio. Token

### Nemotron 3.5 Bolt E4B (Dense)

- **Basis:** Gemma-4-E4B-it, von NVIDIA nachtrainiert (GGUF-Architektur `gemma4`)
- **Parameter:** 8 B gesamt (4 B effektiv)
- **Layer:** 42, davon 35 Sliding-Window (Fenster 512)
- **Kontextfenster:** 64k Token
- **KV-Cache (f16):** 16 KiB/Token global → 1 GB @64k, dazu ~40 MB SWA-Anteil
- **Modalitäten:** Text · Thinking schaltbar · Tool Use (laut Karte kein Bild/Audio)
- **Zusatz:** DFlash-Draft-Modell für Speculative Decoding in llama.cpp (BF16-GGUF)
- **Release:** 23.10.2026
- **Lizenz:** OpenMDW-1.1 (Gemma 4 selbst: Apache 2.0)

### Nemotron Labs Dory1.0-4B (Dense)

- **Parameter:** ~4 B
- **Architektur:** Looped Normalized-GPT (GGUF-Kennung `dory`)
- **Aufbau:** 8 Eingangs-Layer · 20-Layer-Block, der 1-, 2- oder 4-mal durchlaufen wird · 8 Ausgangs-Layer; Sliding-Window und Full Attention im Wechsel
- **Rechenregler:** Schleifenzahl zur Laufzeit; Standard 2. SWE-bench Verified (NVIDIA): 50,3 / 59,5 / 61,8 bei 1 / 2 / 4 Schleifen
- **Kontextfenster:** 256k Token, nur Englisch
- **Training:** 6 T Token (die ersten ~4,5 T in NVFP4)
- **Release:** 16.10.2026
- **Lizenz:** OpenMDW-1.1

### Nemotron 3.5 Decision 8B (Dense)

- **Parameter:** 8,49 B
- **Architektur:** Ministral-3-Dense-Transformer mit bidirektionaler Attention (`NemotronForDecision`), kein Chat-Modell
- **Layer:** 34 (config.json)
- **Attention:** 32 Heads / 8 KV-Heads (GQA), head_dim 128
- **Kontextfenster:** 131.072 Token Eingabe (config.json: 262.144 Positionen)
- **Aufgabe:** Bewertet vorgegebene Optionen in einem Forward-Pass (Tool-/Modellauswahl, Triage, Gating); Eingabe Text und JSON
- **Checkpoints:** BF16 (~17 GB), NVFP4 (~7,1 GB, Blackwell); GGUF bisher nur von der Community (z. B. Q4_K_M ~5,2 GB, braucht ein aktuelles llama.cpp)
- **Release:** 15.12.2026
- **Lizenz:** OpenMDW-1.1 (Basis Ministral-3-8B: Apache 2.0)

## VRAM-Kompatibilität (reale GGUF-Dateigrößen aus models_cache.json)

| Modell | Typ | Größe (Quant) | 6 GB VRAM (z. B. NVIDIA A2000) | 12 GB VRAM (z. B. RTX 3060 Ti) | 16 GB VRAM (z. B. RTX 4060 Ti) | 24 GB VRAM (z. B. RTX 3090 / 4090) | CPU · 16 GB RAM (z. B. Ryzen 7 (AM4)) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Nemotron 3 Nano 4B | Dense | ~2,64–2,92 GB (Q4_K_M / UD-Q4_K_XL) | **Komfortabel**: Q4_K_M plus 128k-KV (2 GB) ≈ 5 GB; 262k (4 GB) passt nicht mehr | **Ultra-Leicht**: Voller 262k-Kontext mit Reserve | **Ultra-Leicht**: Auch Q8_0 mit langem Kontext | **Ultra-Leicht**: Kein sinnvoller Engpass mehr | **Sehr gut**: Klein genug für flotte CPU-Inferenz |
| Nemotron Labs Dory1.0-4B | Dense | ~3,42 GB (Q5_K_M) | **Gut**: Gewichte 3,4 GB; Rest für Kontext. Der KV-Bedarf hängt von der Schleifenzahl ab (Schätzung) | **Ultra-Leicht**: Viel Reserve für langen Kontext | **Ultra-Leicht**: Kein Engpass | **Ultra-Leicht**: Kein Engpass | **Gut nutzbar**: Jede Schleife kostet Rechenzeit; 4 Schleifen auf der CPU spürbar langsamer (Schätzung) |
| Nemotron 3.5 Bolt E4B | Dense | ~5,76 GB (Q4_K_M) | **Nicht sinnvoll**: 5,8 GB Gewichte plus ~0,5 GB Compute-Puffer füllen die Karte; kein Platz für Kontext | **Komfortabel**: Voller 64k-Kontext (~1 GB KV) passt mit Reserve | **Ultra-Leicht**: Auch höhere Quants wie Q6_K oder Q8_0 | **Ultra-Leicht**: Platz für den DFlash-Drafter | **Gut nutzbar**: ~4 B effektive Parameter halten das Tempo brauchbar |
| Elastic 12B-A2B (Community) | MoE 6/128 | ~8,07 GB (i1-Q4_K_S) | **Nicht vollständig**: Nur mit Experten-Offload in den RAM (`--n-cpu-moe`) | **Komfortabel**: 8,1 GB plus 128k-KV (0,75 GB) und Compute-Puffer ≈ 9,2 GB | **Sehr komfortabel**: Platz für 256k oder ein höheres Quant | **Ultra-Leicht**: Q8_0 passt | **Gut nutzbar**: ~9 GB belegt, nur ~2 B aktive Parameter (laut Namen) → brauchbares Tempo |
| Nemotron 3 Nano 30B-A3B | MoE 6/128 | ~19,3 GB (Q3_K_L) | **Nicht möglich**: Nur mit Experten-Offload; Mamba- und Attention-Teile bleiben in der GPU | **Nicht vollständig**: Mit `--n-cpu-moe` und ~16 GB RAM für die Experten nutzbar | **Nur mit Offload**: 19,3 GB passen nicht; ein Teil der Experten muss in den RAM | **Knapp bis gut**: Q3_K_L plus 256k-KV (1,5 GB) und Puffer ≈ 21 GB; höhere Quants brauchen Offload | **Nicht möglich**: 19,3 GB > 16 GB RAM |
| Nemotron 3 Super 120B-A12B | MoE | ~70–75 GB bei 4 Bit (Schätzung) | **Nicht möglich**: Weit über dem VRAM | **Nicht möglich**: Weit über dem VRAM | **Nicht möglich**: Weit über dem VRAM | **Nicht möglich**: Auch mit Offload brauchbar erst ab ~96 GB RAM | **Nicht möglich**: RAM zu klein |
| Nemotron 3 Ultra 550B-A55B | MoE | ~300+ GB bei 4 Bit (Schätzung) | **Nicht möglich**: Rechenzentrum-Klasse | **Nicht möglich**: Rechenzentrum-Klasse | **Nicht möglich**: Rechenzentrum-Klasse | **Nicht möglich**: Rechenzentrum-Klasse | **Nicht möglich**: Rechenzentrum-Klasse |

## Kontextfenster-Skalierung (nur KV-Cache, f16)

| Modell | 4k Token | 32k Token | 256k Token | 1 Mio. Token | Wachstumsverhalten |
| --- | --- | --- | --- | --- | --- |
| Nano 30B-A3B · Elastic 12B-A2B | +0,02 GB | +0,19 GB | +1,5 GB | +6 GB | Sehr geringes Wachstum. Nur 6 von 52 Layern haben einen KV-Cache, mit je 2 KV-Heads. Der Mamba-State wächst nicht mit dem Kontext (~50 MB beim 12B). |
| Nano 4B | +0,06 GB | +0,5 GB | +4 GB | n. v. | Mittleres Wachstum. Nur 4 Attention-Layer, aber mit 8 KV-Heads. Pro Token ist der Cache damit fast dreimal so groß wie beim 30B. Das Modell ist für 262k freigegeben. |
| Bolt E4B | +0,06 GB | +0,5 GB | n. v. | n. v. | Mittleres Wachstum bis 64k (+1 GB). Die Sliding-Window-Layer halten nur 512 Token (~40 MB, konstant). |

## Fähigkeiten & Features

| Modell | Text | Bild/Video/Audio | Thinking | Function Calling | Hybrid / SSM | Kontext (offiziell) |
| --- | --- | --- | --- | --- | --- | --- |
| Nano 30B-A3B | ✅ | ❌ | ✅ | ✅ | ✅ | 1M (Standard 256k) |
| Nano Omni 30B-A3B | ✅ | ✅ | ✅ | ◐ | ✅ | 256k |
| Nano 4B | ✅ | ❌ | ✅ | ✅ | ✅ | 262k |
| Super 120B-A12B | ✅ | ❌ | ✅ | ◐ | ✅ | 1M (Standard 256k) |
| Ultra 550B-A55B | ✅ | ❌ | ✅ | ◐ | ✅ | 1M (Standard 256k) |
| Bolt E4B | ✅ | ❌ | ✅ | ✅ | ❌ | 64k |
| Dory1.0-4B | ✅ | ❌ | ◐ | ◐ | ❌ | 256k |

> **Hybrid-Architektur:** Nemotron 3 wechselt Mamba-2-Layer (Zustandsraummodell mit festem Zustand pro Layer) mit MoE- oder MLP-Layern ab und setzt nur wenige Attention-Layer ein. Beim 30B-A3B sind es 6 von 52, beim Nano 4B 4 von 42. Nur diese Layer brauchen einen mit dem Kontext wachsenden KV-Cache: 6 × 2 × 2 KV-Heads × 128 × 2 Byte = 6 KiB pro Token beim 30B und 12B, 4 × 2 × 8 × 128 × 2 Byte = 16 KiB beim Nano 4B. Deshalb ist die Million Token beim 30B mit ~6 GB KV-Cache erreichbar, während ein reiner Transformer dieser Größe ein Vielfaches braucht. **Achtung bei der Cache-Schätzung:** Der Cache-Eintrag des Nano 30B-A3B in `models_cache.json` weist 559.104 Byte pro Token aus. Das stammt aus einer Heuristik mit 32 KV-Heads auf allen Layern und ist um den Faktor ~90 zu hoch. Der Eintrag des Elastic 12B-A2B mit 6 KiB bildet die Hybrid-Architektur richtig ab. Der Dory-Eintrag (288 KiB pro Token, 72 Layer) ist ebenfalls nur eine Obergrenze: Das Modell durchläuft einen gemeinsamen Block mehrfach, die Karte spricht von einem Ein-Schleifen-KV-Footprint. Der reale Bedarf wurde nicht geprüft. **MoE-Effizienz:** Das Gewicht von 30B-A3B (19–25 GB je nach Quant) muss komplett in VRAM oder RAM liegen, gerechnet werden aber nur ~3,5 B Parameter pro Token. Mit `--n-cpu-moe` lassen sich die Experten in den RAM auslagern, während Mamba-, Attention- und geteilte Teile auf der GPU bleiben. **Elastic:** Nemotron Labs 3 Elastic bündelt 12B, 23B und 30B in einem Checkpoint. Offiziell von NVIDIA existiert der 30B-A3B-Checkpoint in BF16, FP8 und NVFP4. Das lokal gecachte 12B-A2B stammt von einem Community-Extrakt mit imatrix-Quants (mradermacher, i1) und ist nicht von NVIDIA getestet. Die Angabe „A2B“ steht nur im Community-Namen. **Reasoning:** Bei Nano, Super, Ultra und Bolt ist Thinking über `enable_thinking` im Chat-Template schaltbar und standardmäßig aktiv. Super und Ultra bieten zusätzlich Low- bzw. Medium-Effort-Modi und ein Token-Budget für die Reasoning-Spur. Für Tool-Calling empfiehlt NVIDIA Temperature 0,6, für Reasoning 1,0 (jeweils top_p 0,95). Der vLLM-Tool-Parser ist `qwen3_coder`. **Lizenz:** Nano, Super und die kleinen Nemotron-3-Modelle stehen unter der NVIDIA Nemotron Open Model License (kommerziell erlaubt). Ultra, Bolt, Dory und Decision verwenden OpenMDW-1.1. Die Lizenz des Elastic- und des Omni-Checkpoints wurde nicht geprüft. **Nemotron 4:** NVIDIA hat die Familie am 01.12.2026 angekündigt (GTC Washington). Nemotron 4 Super soll Anfang 2027 erscheinen, Ultra und Lightning folgen später. Parameterzahlen, Kontext und Lizenz sind noch nicht veröffentlicht, daher gibt es auf dieser Seite noch keine Einträge. **Nicht auf dieser Seite:** Die älteren Llama-Nemotron-Modelle (Llama-Basis) und die Nemotron-Nano-9B-v2-Reihe. Die Nano 4B stammt aus dem 9B-v2, die Seite listet ihn aber nicht. **Quellen:** Architektur und Quant-Größen von Nano 30B-A3B (Q3_K_L), Nano 4B, Elastic 12B-A2B, Bolt E4B und Dory1.0-4B stammen aus lokal gecachten GGUF-Headern (`models_cache.json`). Layer, Parameter, Kontext, Lizenz und Release-Daten stammen aus den Hugging-Face-Modellkarten von NVIDIA (Nano 30B-A3B, Nano 4B, Super, Ultra, Bolt) sowie aus Suchergebnissen für Elastic, Omni und Dory (Dory: arXiv-Paper und Drittberichte). Größen von Super und Ultra sind aus der Parameterzahl bei 4 Bit geschätzt, weil keine GGUF-Dateien geprüft wurden.
