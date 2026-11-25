import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
OUT_DIR = PROJ / "logs_baixados"
MODAL_BIN = Path(r"C:\Users\nextm\.gemini\antigravity\scratch\talking-avatar-openspline\.venv\Scripts\modal.exe")
VOLUME_NAME = "sibem-interaction-logs"


def download_logs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [str(MODAL_BIN) if MODAL_BIN.is_file() else "modal", "volume", "get", "--force", VOLUME_NAME, "/", str(OUT_DIR)]
    print("Baixando logs do Modal Volume:", VOLUME_NAME)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        sys.exit(res.returncode)
    print(res.stdout.strip())


def analyze_and_export():
    files = sorted(OUT_DIR.rglob("interactions-*.jsonl"))
    if not files:
        print("Nenhum arquivo interactions-*.jsonl encontrado ainda.")
        return

    records = []
    for f in files:
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    turns = [r for r in records if r.get("kind", "turn") == "turn"]
    client_events = [r for r in records if r.get("kind") == "client_event"]
    errors = [r for r in turns if r.get("status") == "error"]
    client_errors = [r for r in client_events if r.get("level") == "error"]

    ttft = [r["ttftMs"] for r in turns if isinstance(r.get("ttftMs"), (int, float))]
    first_audio = [r["firstAudioMs"] for r in turns if isinstance(r.get("firstAudioMs"), (int, float))]
    total_ms = [r["totalMs"] for r in turns if isinstance(r.get("totalMs"), (int, float))]

    topics = Counter()
    for r in turns:
        for ref in r.get("guiaRefs") or []:
            topics[ref.get("title") or ref.get("id") or "outro"] += 1

    csv_path = OUT_DIR / "relatorio_interacoes.csv"
    fields = [
        "tsBr", "kind", "sessionId", "mode", "audience", "gesture", "status",
        "userMessage", "reply", "guiaRefs", "webSearchUsed", "ttsProvider",
        "ttftMs", "firstAudioMs", "totalMs", "event", "errorMessage",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(fields)
        for r in records:
            w.writerow([
                r.get("tsBr") or r.get("ts", ""),
                r.get("kind", "turn"),
                r.get("sessionId", ""),
                r.get("mode", ""),
                r.get("audience", ""),
                r.get("gesture", ""),
                r.get("status") or r.get("level", ""),
                r.get("userMessage", ""),
                r.get("reply", ""),
                "; ".join(f"{g.get('id')}(p.{g.get('pages')})" for g in (r.get("guiaRefs") or [])),
                r.get("webSearchUsed", ""),
                r.get("ttsProvider", ""),
                r.get("ttftMs", ""),
                r.get("firstAudioMs", ""),
                r.get("totalMs", ""),
                r.get("event", ""),
                r.get("errorMessage") or (json.dumps(r.get("detail"), ensure_ascii=False) if r.get("detail") else ""),
            ])

    avg = lambda arr: f"{round(sum(arr) / len(arr))} ms" if arr else "n/a"
    print("\n================ RESUMO DOS LOGS SIBEM ================")
    print(f"Arquivos JSONL:   {len(files)} ({', '.join(f.name for f in files)})")
    print(f"Total de turnos:  {len(turns)} (erros: {len(errors)})")
    print(f"Eventos cliente:  {len(client_events)} (erros: {len(client_errors)})")
    print(f"Latencia media:   TTFT={avg(ttft)} | 1o Audio={avg(first_audio)} | Total={avg(total_ms)}")
    if topics:
        print("Top temas Guia:")
        for t, c in topics.most_common(8):
            print(f"  - {t}: {c}")
    if errors or client_errors:
        print("Ultimos erros:")
        for e in (errors + client_errors)[-10:]:
            print(f"  [{e.get('tsBr')}] {e.get('kind')} {e.get('event') or e.get('mode')}: {e.get('errorMessage') or e.get('detail')}")
    print(f"\nCSV Excel salvo em: {csv_path}")


if __name__ == "__main__":
    download_logs()
    analyze_and_export()
