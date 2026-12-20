# Inkling (Thinking Machines)

*Thinking Machines Lab · MoE, Multimodal, Agentic · seit Juli 2026 (offene Gewichte) · Stand Dezember 2026*

**Merkmale:** MoE · Sliding Window + Global · Agentic · Vision · Reasoning-Effort · Apache 2.0

## Architektur & Parameter

### Inkling 975B-A41B (MoE 6/256 + 2 shared, Vision, Audio, Thinking)

- **Aktive Parameter:** 41 B
- **Parameter gesamt:** 975 B
- **Experten:** 6 aktiv / 256 geroutet + 2 shared (Sigmoid-Router, Aux-Loss-frei)
- **Attention:** Sliding Window und Global im Verhältnis 5:1, 8 KV-Heads; relative Positions-Embeddings statt RoPE; Short-Convolutions nach K/V-Projektion
- **Kontextfenster:** 1 M Token
- **Eingabe:** Text · Bild · Audio (WAV, 16 kHz), encoderfrei (Ausgabe: Text)
- **Besonderheit:** Steuerbarer Thinking-Aufwand; 45 T Token Pretraining (Text, Bild, Audio, Video)
- **Gewichte:** BF16 und NVFP4 (NVFP4 für Blackwell); HF: thinkingmachines/inkling
- **Veröffentlicht:** 15. Juli 2026
- **Lizenz:** Apache 2.0

### Inkling-Small 276B-A12B (MoE, Vision, Audio, Vorschau)

- **Aktive Parameter:** 12 B
- **Parameter gesamt:** 276 B
- **Eingabe:** Text · Bild · Audio
- **Gewichte:** BF16 und NVFP4; HF: thinkingmachines/Inkling-Small
- **Besonderheit:** Beginn als Vorschau; laut Hersteller auf einigen Benchmarks auf Niveau des großen Inkling
- **Veröffentlicht:** Ende Juli 2026
- **Lizenz:** Apache 2.0

### Inkling 2 Small 594B-A17B (MoE 8/384, Vision, Agentic)

- **Aktive Parameter:** 17 B
- **Parameter gesamt:** 594 B
- **Experten:** 8 aktiv / 384
- **Layer:** 48 (lokale und globale Attention gemischt, Vision Transformer)
- **Kontextfenster:** 1 M Token
- **Eingabe:** Text · Bild (Ausgabe: Text)
- **Gewichte:** NVFP4 (nativ) und MXFP8; mindestens ~500 GB (NVFP4) bzw. ~800 GB (MXFP8) GPU-Speicher
- **Veröffentlicht:** 12. November 2026 (Tinker seit 5. November)
- **Lizenz:** Apache 2.0

### Inkling 2 Mini 26.4B-A3.4B (MoE 8/128, Vision, Looped Layers)

- **Aktive Parameter:** 3,4 B (~5,4 B effektiv pro Token durch 3 Durchläufe)
- **Parameter gesamt:** 26,4 B
- **Experten:** 8 aktiv / 128 pro Layer
- **Layer:** 24 (die mittleren 12 laufen dreimal mit geteilten Gewichten, 48 Anwendungen pro Token)
- **Attention:** Hybrid aus lokalen und globalen Layern
- **Kontextfenster:** 1 M Token
- **Eingabe:** Text · Bild (Ausgabe: Text)
- **Besonderheit:** Reasoning-Effort einstellbar, Minimum schaltet Reasoning nicht ganz ab; Token- und Turn-Limits setzen, da Reasoning-Schleifen möglich sind
- **Gewichte:** ~20 GB (NVFP4/MXFP8 gemischt); HF: thinkingmachines/Inkling-2-Mini
- **Hardware (Modellkarte):** DGX Spark, Apple Silicon ab 32 GB oder GPU ab 32 GB VRAM
- **Veröffentlicht:** 20. November 2026
- **Lizenz:** Apache 2.0

### Inkling 2 Mini Base 26.4B-A3.4B (MoE 8/128, Looped Layers, Base)

- **Aktive Parameter:** 3,4 B (~5,4 B effektiv pro Token durch 3 Durchläufe)
- **Parameter gesamt:** 26,4 B
- **Besonderheit:** Base-Checkpoint ohne Post-Training, Grundlage von Inkling 2 Mini; gleiche Architektur; für Fine-Tuning und Forschung, nicht für Chat; beschnitten und per Distillation aus einem größeren internen Base-Modell nachtrainiert
- **Gewichte:** HF: thinkingmachines/Inkling-2-Mini-Base (auch auf Tinker)
- **Veröffentlicht:** 11. Dezember 2026
- **Lizenz:** Apache 2.0

## VRAM-Kompatibilität (Q4-Quantisierung)

| Modell | Typ | VRAM Q4 | 6 GB VRAM (z. B. NVIDIA A2000) | 12 GB VRAM (z. B. RTX 3060 Ti) | 16 GB VRAM (z. B. RTX 4060 Ti) | 24 GB VRAM (z. B. Intel Arc Pro B60) | CPU · 16 GB RAM (z. B. Ryzen 7 (AM4)) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Inkling (975 B, 41 B aktiv) | MoE 6/256 Vision | ~550 GB (NVFP4, Schätzung) | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: Nur Datacenter oder Multi-GPU Blackwell |
| Inkling-Small (276 B, 12 B aktiv) | MoE Vision | ~155 GB (NVFP4, Schätzung) | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: Selbst 4 Bit braucht ~150 GB; nur Workstation mit ≥ 192 GB RAM |
| Inkling 2 Small (594 B, 17 B aktiv) | MoE 8/384 Vision | ~500 GB (NVFP4, offiziell) | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: VRAM viel zu klein | **Nicht möglich**: Nur Datacenter oder Multi-GPU Blackwell |
| Inkling 2 Mini (26,4 B, 3,4 B aktiv) | MoE 8/128 Vision | ~17,6 GB | **Nicht möglich**: Selbst UD-IQ1_S (7,8 GB) sprengt 6 GB; mit `--n-cpu-moe` und genug RAM möglich | **Grenzbereich**: UD-IQ2_XXS (8,5 GB) oder UD-IQ3_XXS (11,7 GB) mit kurzem Kontext; Qualitätsverlust bei kleinen Stufen | **Grenzbereich**: Q4 passt nicht; UD-Q3_K_XL (13,6 GB) mit begrenztem Kontext, oder Q4 mit `--n-cpu-moe` | **Komfortabel**: UD-Q4_K_XL (17,6 GB) mit Platz für Kontext; UD-Q8_K_XL (22,9 GB) knapp | **Nicht möglich**: Q4 sprengt 16 GB RAM; UD-IQ1_S (7,8 GB) möglich, aber schwach · nur 3,4 B aktiv, daher für ein 26-B-Modell vergleichsweise schnell (Schätzung ~8 Tok/Sek) |

## Fähigkeiten & Modalitäten

| Modell | Text | Code | Vision | Thinking | Function Calling | Multilingual | Kontext | Lizenz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Inkling 975B | ✅ | ✅ | ✅ (Bild und Audio) | ✅ (Steuerbarer Thinking-Aufwand) | ✅ (Agentisches Tool-Use) | ◐ (Sprachabdeckung nicht im Detail belegt) | 1M | Apache 2.0 |
| Inkling-Small 276B | ✅ | ✅ | ✅ (Bild und Audio) | ✅ (Thinking laut Hersteller) | ✅ (Agentisches Tool-Use) | ◐ (Sprachabdeckung nicht im Detail belegt) | n/s | Apache 2.0 |
| Inkling 2 Small 594B | ✅ | ✅ | ✅ (Text, Bild) | ✅ (Reasoning-Effort) | ✅ (Agentisches Tool-Use) | ◐ (Sprachabdeckung nicht im Detail belegt) | 1M | Apache 2.0 |
| Inkling 2 Mini 26B | ✅ | ✅ | ✅ (Text, Bild) | ✅ (Reasoning-Effort (Minimum schaltet nicht ganz ab)) | ✅ (Agentisches Tool-Use) | ◐ (Sprachabdeckung nicht im Detail belegt) | 1M | Apache 2.0 |

## Quantisierungen

| Modell | Format | Variante | VRAM | Hinweis |
| --- | --- | --- | --- | --- |
| Inkling 2 Mini | GGUF | UD-IQ1_S | ~7,8 GB | UD-IQ1_M ~8,0 GB; kleinste Stufe (unsloth) |
| Inkling 2 Mini | GGUF | UD-IQ2_XXS | ~8,5 GB | UD-Q2_K_XL ~9,1 GB |
| Inkling 2 Mini | GGUF | UD-IQ3_XXS | ~11,7 GB | UD-Q3_K_XL ~13,6 GB; für 16-GB-Karten |
| Inkling 2 Mini | GGUF | UD-IQ4_XS | ~15,7 GB | UD-Q4_K_M ~16,6 GB |
| Inkling 2 Mini | GGUF | UD-Q4_K_XL | ~17,6 GB | Empfohlen für 24-GB-Karten |
| Inkling 2 Mini | GGUF | UD-Q8_K_XL | ~22,9 GB | Nahezu verlustfrei; 24-GB-Karte mit kurzem Kontext |
| Inkling 2 Mini | Offiziell | NVFP4/MXFP8 gemischt | ~20 GB | Modellkarte nennt Hardware ab 32 GB VRAM oder Unified Memory |
| Inkling 2 Small | Offiziell | NVFP4 | ~500 GB | Mindestens ~500 GB aggregierter GPU-Speicher (Modellkarte) |
| Inkling 2 Small | Offiziell | MXFP8 | ~800 GB | Mindestens ~800 GB aggregierter GPU-Speicher (Modellkarte) |
| Inkling 975B / Small 276B | Offiziell | BF16 · NVFP4 | n/s | Dateigrößen nicht angegeben; NVFP4 grob ~4,5 Bit je Parameter (Schätzung) |

## Deployment

### GGUF und MoE-Optimierung (Inkling 2 Mini) (llama.cpp)

- **Server:** llama serve -hf unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M
- **GPU-Offload:** -ngl 999
- **MoE-Experten in RAM:** --n-cpu-moe
- **KV-Quantisierung:** --cache-type-k q8_0 --cache-type-v q8_0
- **GGUF-Quelle:** unsloth (Inkling 2 Mini)

### Laufzeiten und Cloud (Server)

- **Inferenz:** SGLang · vLLM · TokenSpeed · Hugging Face Transformers · Unsloth · NVIDIA NIM/Dynamo
- **Lokal (Mini):** llama.cpp · Ollama · Exo Labs (Apple Silicon) · Llama App
- **Fine-Tuning:** Tinker (Thinking Machines); Miles, SkyRL, Snowflake Cortex Training
- **Hosted API:** Together AI · Fireworks · Modal · Databricks · Baseten

> **Hinweise:**  
>  · Die Q4-Größe von Inkling 2 Mini stammt von der unsloth-Seite (UD-Q4_K_XL, ohne KV-Cache und ohne mmproj). Für Inkling, Inkling-Small und Inkling 2 Small nennt der Hersteller keine Dateigrößen. Die Werte sind für Inkling und Small aus den Parameterzahlen geschätzt (NVFP4 ~4,5 Bit je Parameter), für Inkling 2 Small stammt der Wert aus der Modellkarte.  
>  · Layer-Zahl, Hidden-Size, Attention-Heads, Head-Dim und Vokabular sind für keines der Modelle veröffentlicht (Ausnahme: Layer bei Inkling 2 Small und Mini, KV-Heads bei Inkling). Deshalb fehlt die KV-Cache-Tabelle. Bei 1 M Token Kontext ist der Cache aber nicht zu vernachlässigen, besonders bei den globalen Layern.  
>  · Inkling 2 Mini wiederholt die mittleren 12 von 24 Layern dreimal. Das spart Parameter, nicht aber Rechenzeit: pro Token wirken ~5,4 B Parameter statt 3,4 B. Alle 26,4 B müssen im Speicher liegen.  
>  · Bei MoE-Modellen müssen alle Experten im Speicher liegen. Die großen Inkling-Modelle brauchen auch mit 12 bis 41 B aktiven Parametern mehrere hundert GB.  
>  · Das Reasoning lässt sich bei Mini nicht vollständig abschalten und kann in Schleifen laufen. Die Modellkarte rät zu Limits für Ausgabe-Token und Agent-Turns.  
>  · Inkling Interaction (17. Dezember 2026, Inkling-2-Familie, ~410 B gesamt / 11,6 B aktiv, Echtzeit-Voice/Video) erscheint nur über Warteliste und Partner-Zugang, ohne offene Gewichte, und fehlt deshalb in den Tabellen. Inkling 2 Mini Base ist ein Base-Checkpoint ohne Chat-Training und steht nicht in den Tabellen.  
>  · Apache 2.0 gilt für alle Inkling-Modelle. Offen sind die Gewichte, nicht Trainingsdaten oder Trainingsprozess. Die Benchmarks stammen vom Hersteller (z. B. Inkling 2 Mini: 79,2 % SWE-bench Verified, bash only).  
>  · Die Angaben stammen aus der Ankündigung, den Hugging-Face-Modellkarten und Sekundärquellen und sind nicht aus den Gewichten verifiziert. Zu Inkling-Small liegt nur wenig vor; Kontext und Architektur sind dort „n/s“ (nicht angegeben).
