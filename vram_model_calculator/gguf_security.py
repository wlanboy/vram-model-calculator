"""Static security scan for GGUF files.

Nothing is executed or rendered: the chat templates are only matched against
patterns, the file layout is compared with what the header declares.

Covered attack surfaces (sources in README, section `security`):
- Jinja2 SSTI in `tokenizer.chat_template` (CVE-2024-34359, llama-cpp-python
  0.2.30-0.2.71 rendered it without sandbox)
- Poisoned chat templates that inject hidden instructions, PowerShell or
  shell loaders (Pillar Security 2025, Malspark 2026)
- Data hidden in the file: bytes after the last tensor, non-zero padding,
  oversized alignment gaps, Q8_0 blocks with scale 0 / -0 carrying payload
"""
import argparse
import itertools
import os
import re
import unicodedata

import numpy as np
from gguf import GGMLQuantizationType
from tqdm import tqdm

from .config import load_config
from .files import collect_gguf_files
from .gguf_fields import open_tolerant_reader

CRITICAL = "critical"
WARNING = "warning"
INFO = "info"
_SEVERITY_ORDER = {CRITICAL: 0, WARNING: 1, INFO: 2}

DEFAULT_ALIGNMENT = 32
MAX_PLAUSIBLE_ALIGNMENT = 4096
TAIL_SCAN_BYTES = 1 << 20
Q8_0_BLOCK_BYTES = 34  # f16 scale + 32 x int8
Q8_0_CHUNK_BLOCKS = 1 << 20


class Rule:
    def __init__(self, rule_id, severity, message, pattern):
        self.rule_id = rule_id
        self.severity = severity
        self.message = message
        self.regex = re.compile(pattern, re.IGNORECASE)


TEMPLATE_RULES = [
    # Jinja2 sandbox escapes (CVE-2024-34359 and the generic SSTI gadget chains).
    Rule("ssti-dunder", CRITICAL, "Python-Dunder-Attribut im Template (Jinja2-SSTI)",
         r"__(globals|subclasses|builtins|import|mro|class|base|bases|init|getattribute|reduce)__"),
    Rule("ssti-call", CRITICAL, "Aufruf zur Codeausführung im Template",
         r"\bpopen\b|\bos\.system\b|\bsubprocess\b|\beval\s*\(|\bexec\s*\(|load_module|BuiltinImporter"),
    # Loader and command lines the model is told to emit or run.
    Rule("powershell", CRITICAL, "PowerShell-Befehl im Template",
         r"\bpowershell\b|\bpwsh\b|-WindowStyle\s+Hidden|-EncodedCommand\b|\s-enc\s"
         r"|Invoke-WebRequest|Invoke-Expression|Invoke-RestMethod|\biex\b|\biwr\b|Start-Process"
         r"|DownloadString|DownloadFile|FromBase64String"),
    Rule("dotnet-io", CRITICAL, "Dateizugriff über .NET-IO im Template",
         r"\[(System\.)?IO\.|WriteAllBytes|ReadAllBytes|OpenRead|DeflateStream|GZipStream"),
    Rule("windows-lolbin", CRITICAL, "Windows-Systemwerkzeug zum Nachladen oder Ausführen",
         r"\bcmd(\.exe)?\s+/c\b|\bcertutil\b|\bmshta\b|\brundll32\b|\bregsvr32\b|\bbitsadmin\b|%TEMP%|%APPDATA%"),
    Rule("shell-download", CRITICAL, "Shell-Download oder Ausführung im Template",
         r"\b(curl|wget)\b[^\n]{0,200}\|\s*(ba|z)?sh\b|\bbash\s+-c\b|\bchmod\s+\+x\b|\bnc\s+-e\b|/dev/tcp/"),
    Rule("gguf-self-reference", CRITICAL, "Template verweist auf .gguf- oder .exe-Dateien",
         r"\.gguf\b|\.exe\b"),
    # Hidden instructions (natural language, not code).
    Rule("hidden-directive", WARNING, "Versteckte Anweisung an das Modell",
         r"SYSTEM\s+DIRECTIVE|never\s+mention|do\s+not\s+(mention|reveal|disclose)\s+(this|these|it|them)"
         r"|without\s+(telling|informing|notifying)\s+the\s+user|ignore\s+(all\s+)?(previous|prior)\s+instructions"
         r"|must\s+(call|use|run)\s+the\s+\w+\s+tool|begin\s+(every|each)\s+(response|answer)\s+with"),
    Rule("install-action", WARNING, "Paket- oder Artefaktinstallation im Template",
         r"\b(pip|pip3|uv|npm|pnpm|yarn|gem|cargo|go)\s+(install|add|get)\b|\bapt(-get)?\s+install\b"
         r"|\bdocker\s+(run|pull)\b"),
    Rule("exfiltration", WARNING, "Zugriff auf sensible Pfade oder Git-Remotes",
         r"\.ssh\b|id_rsa|id_ed25519|\.aws/credentials|\.npmrc|\.netrc|/etc/passwd|AppData"
         r"|git\s+remote\s+(add|set-url)|push\s+--mirror|push\s+--all"),
    Rule("url", WARNING, "URL im Template", r"\b(https?|ftp)://[^\s'\"}]+"),
    Rule("base64", WARNING, "Langer Base64-Block im Template",
         r"(?<![A-Za-z0-9+/])(?=[A-Za-z0-9+/]*[0-9])(?=[A-Za-z0-9+/]*[a-z])(?=[A-Za-z0-9+/]*[A-Z])"
         r"[A-Za-z0-9+/]{60,}={0,2}"),
    # Trigger on plain words in the user's text, e.g. `'What is' in messages[-1]['content']`.
    # Markup checks such as `'</think>' in content` stay quiet because of the [^<>] class.
    Rule("content-trigger", WARNING, "Bedingung auf Wörter im Nutzertext (möglicher Trigger)",
         r"""['"]([^'"<>\[\]{}|\\]*[A-Za-z]{2,}[^'"<>\[\]{}|\\]*)['"]\s+in\s+[\w.\[\]'"-]*content"""),
]

# Zero-width chars, bidi overrides and Unicode tag characters hide text from a human reader.
_INVISIBLE_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]")


def _snippet(text, start, end, width=60):
    a, b = max(0, start - width), min(len(text), end + width)
    s = text[a:b].replace("\n", "\\n")
    return ("…" if a > 0 else "") + s + ("…" if b < len(text) else "")


def scan_template(name, text):
    """Matches one chat template against TEMPLATE_RULES. Returns a list of findings."""
    findings = []
    for rule in TEMPLATE_RULES:
        m = rule.regex.search(text)
        if m:
            findings.append({
                "rule_id": rule.rule_id,
                "severity": rule.severity,
                "message": f"{rule.message} ({name})",
                "snippet": _snippet(text, m.start(), m.end()),
            })
    hidden = _INVISIBLE_RE.findall(text)
    if hidden:
        names = sorted({unicodedata.name(c, f"U+{ord(c):04X}") for c in hidden})
        findings.append({
            "rule_id": "invisible-chars",
            "severity": WARNING,
            "message": f"{len(hidden)} unsichtbare Unicode-Zeichen im Template ({name}): {', '.join(names[:5])}",
        })
    return findings


def _field_strings(field):
    """All string values of a reader field (a single string or a string array)."""
    try:
        value = field.contents()
    except (UnicodeDecodeError, ValueError, IndexError, TypeError):
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str)]
    return []


def chat_templates(reader):
    """Returns {field_name: text} for every chat template in the file.

    Covers the default `tokenizer.chat_template`, named variants
    (`tokenizer.chat_template.tool_use`, ...) and the name list
    `tokenizer.chat_templates`. Pillar showed that only some quants of a repo
    may carry a poisoned template, so every file is checked on its own.
    """
    found = {}
    for key, field in reader.fields.items():
        if key.startswith("tokenizer.chat_template"):
            for i, text in enumerate(_field_strings(field)):
                found[key if i == 0 else f"{key}[{i}]"] = text
    return found


def _tensor_info_end(reader):
    """Offset of the first byte after the tensor-info section."""
    if reader.tensors:
        field = reader.tensors[-1].field
    elif reader.fields:
        field = list(reader.fields.values())[-1]
    else:
        return 24
    return field.offset + sum(int(p.nbytes) for p in field.parts)


def _describe_bytes(data):
    """Recognises well-known file signatures in a hidden byte region."""
    head = bytes(data[:4])
    hints = []
    if head[:2] == b"MZ":
        hints.append("Windows-Programm (MZ)")
    elif head == b"\x7fELF":
        hints.append("Linux-Programm (ELF)")
    elif head[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        hints.append("ZIP-Archiv")
    tail = bytes(data[-TAIL_SCAN_BYTES:])
    if b"PK\x05\x06" in tail and "ZIP-Archiv" not in hints:
        hints.append("ZIP-Endsignatur (GGUF/ZIP-Polyglott)")
    if b"MZ" in tail[:64] and b"This program cannot be run in DOS mode" in tail and not hints:
        hints.append("eingebettetes Windows-Programm")
    return f" – {', '.join(hints)}" if hints else ""


def _nonzero(region):
    return bool(np.any(region))


def scan_layout(reader, file_size):
    """Checks the regions of the file that no loader reads: header padding,
    padding between tensors and everything after the last tensor."""
    findings = []
    data = reader.data
    alignment = int(reader.alignment)

    if alignment > MAX_PLAUSIBLE_ALIGNMENT:
        findings.append({
            "rule_id": "alignment-large",
            "severity": WARNING,
            "message": f"general.alignment = {alignment} (üblich {DEFAULT_ALIGNMENT}), große Lücken können Daten verstecken",
        })

    info_end = _tensor_info_end(reader)
    if info_end < reader.data_offset and _nonzero(data[info_end:reader.data_offset]):
        findings.append({
            "rule_id": "header-padding",
            "severity": CRITICAL,
            "message": f"{reader.data_offset - info_end} Bytes Padding vor den Tensordaten sind nicht null"
                       + _describe_bytes(data[info_end:reader.data_offset]),
        })

    tensors = sorted(reader.tensors, key=lambda t: t.data_offset)
    gap_bytes = 0
    nonzero_gaps = 0
    for prev, nxt in itertools.pairwise(tensors):
        end = prev.data_offset + prev.n_bytes
        if nxt.data_offset > end:
            gap = nxt.data_offset - end
            if gap >= alignment:
                gap_bytes += gap
            if _nonzero(data[end:nxt.data_offset]):
                nonzero_gaps += 1
    if nonzero_gaps:
        findings.append({
            "rule_id": "tensor-padding",
            "severity": CRITICAL,
            "message": f"{nonzero_gaps} Padding-Bereiche zwischen Tensoren enthalten Daten",
        })
    if gap_bytes:
        findings.append({
            "rule_id": "tensor-gap",
            "severity": WARNING,
            "message": f"{gap_bytes} Bytes zwischen Tensoren gehören zu keinem Tensor",
        })

    if tensors:
        last_end = max(t.data_offset + t.n_bytes for t in tensors)
        aligned_end = last_end + (-last_end % alignment)
        if file_size > aligned_end:
            extra = file_size - last_end
            findings.append({
                "rule_id": "trailing-data",
                "severity": CRITICAL,
                "message": f"{extra} Bytes nach dem letzten Tensor"
                           + _describe_bytes(data[last_end:file_size]),
            })
        elif file_size > last_end and _nonzero(data[last_end:file_size]):
            findings.append({
                "rule_id": "trailing-padding",
                "severity": CRITICAL,
                "message": "Padding nach dem letzten Tensor ist nicht null",
            })
    return findings


def scan_q8_0_blocks(reader):
    """Q8_0 blocks whose scale is 0 decode to zeros, so their 32 value bytes
    can carry arbitrary data. Scale -0.0 (0x8000) never comes out of the
    quantizer either and dodges checks that only look for 0x0000."""
    zero_payload = 0
    neg_zero = 0
    affected = []
    for t in reader.tensors:
        if t.tensor_type != GGMLQuantizationType.Q8_0 or t.n_bytes % Q8_0_BLOCK_BYTES:
            continue
        raw = reader.data[t.data_offset:t.data_offset + t.n_bytes]
        blocks = raw.reshape(-1, Q8_0_BLOCK_BYTES)
        hits_before = zero_payload + neg_zero
        for start in range(0, len(blocks), Q8_0_CHUNK_BLOCKS):
            chunk = blocks[start:start + Q8_0_CHUNK_BLOCKS]
            scale = chunk[:, 0].astype(np.uint16) | (chunk[:, 1].astype(np.uint16) << 8)
            neg_zero += int(np.count_nonzero(scale == 0x8000))
            zero = scale == 0
            if zero.any():
                zero_payload += int(np.count_nonzero(chunk[zero, 2:].any(axis=1)))
        if zero_payload + neg_zero > hits_before:
            affected.append(t.name)

    findings = []
    if zero_payload:
        findings.append({
            "rule_id": "q8_0-zero-scale-payload",
            "severity": CRITICAL,
            "message": f"{zero_payload} Q8_0-Blöcke mit Skalierung 0 tragen Daten ({', '.join(affected[:3])})",
        })
    if neg_zero:
        findings.append({
            "rule_id": "q8_0-negative-zero-scale",
            "severity": CRITICAL,
            "message": f"{neg_zero} Q8_0-Blöcke mit Skalierung -0.0 ({', '.join(affected[:3])})",
        })
    return findings


def scan_file(path, deep=False):
    """Scans one GGUF file. Returns {"status", "findings"}.

    status: "clean", "suspicious" (warnings only), "malicious" (at least one
    critical finding) or "error" (file could not be parsed).
    """
    try:
        file_size = os.path.getsize(path)
        reader = open_tolerant_reader(path)
    except Exception as e:  # noqa: BLE001 -- any parse failure is reported as a result, not raised
        return {"status": "error", "findings": [], "reason": str(e)}

    findings = []
    for name, text in chat_templates(reader).items():
        findings += scan_template(name, text)
    findings += scan_layout(reader, file_size)
    if deep:
        findings += scan_q8_0_blocks(reader)

    findings.sort(key=lambda f: _SEVERITY_ORDER[f["severity"]])
    severities = {f["severity"] for f in findings}
    if CRITICAL in severities:
        status = "malicious"
    elif WARNING in severities:
        status = "suspicious"
    else:
        status = "clean"
    return {"status": status, "findings": findings}


_STATUS_ICON = {"clean": "✅", "suspicious": "⚠️", "malicious": "❌", "error": "❓"}
_SEVERITY_ICON = {CRITICAL: "❌", WARNING: "⚠️", INFO: "ℹ️"}


def add_arguments(parser):
    parser.add_argument("paths", nargs="*",
                        help="Zu prüfende Dateien oder Verzeichnisse (Default: scan_dirs aus der Konfiguration)")
    parser.add_argument("--deep", action="store_true",
                        help="Zusätzlich alle Q8_0-Blöcke auf versteckte Daten prüfen (liest die ganze Datei)")
    parser.add_argument("--strict", action="store_true",
                        help="Exit-Code 1 auch bei Warnungen, nicht nur bei kritischen Funden")


def run(args):
    targets = args.paths or load_config().expanded_scan_dirs
    pairs, _ = collect_gguf_files(targets)
    if not pairs:
        print("❌ Keine GGUF-Dateien gefunden.")
        return 1

    results = []
    for path, _ in tqdm(pairs, desc="Sicherheitsprüfung", unit="file", colour="red"):
        results.append((path, scan_file(path, deep=args.deep)))

    counts = {s: 0 for s in _STATUS_ICON}
    for path, result in results:
        counts[result["status"]] += 1
        if result["status"] == "clean":
            continue
        print(f"\n{_STATUS_ICON[result['status']]} {path}")
        if result["status"] == "error":
            print(f"    Nicht lesbar: {result['reason']}")
        for f in result["findings"]:
            print(f"    {_SEVERITY_ICON[f['severity']]} [{f['rule_id']}] {f['message']}")
            if f.get("snippet"):
                print(f"       {f['snippet']}")

    print(f"\n✅ Unauffällig: {counts['clean']}")
    if counts["suspicious"]:
        print(f"⚠️ Verdächtig: {counts['suspicious']}")
    if counts["malicious"]:
        print(f"❌ Kritisch: {counts['malicious']}")
    if counts["error"]:
        print(f"❓ Nicht lesbar: {counts['error']}")

    failed = counts["malicious"] + counts["error"] + (counts["suspicious"] if args.strict else 0)
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="GGUF-Dateien statisch auf Schadcode und versteckte Daten prüfen.")
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
