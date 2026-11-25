import os
import subprocess
import sys
import urllib.request
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
MODAL_BIN = Path(r"C:\Users\nextm\.gemini\antigravity\scratch\talking-avatar-openspline\.venv\Scripts\modal.exe")


def main():
    if len(sys.argv) < 2 or sys.argv[1].lower() not in ("on", "off"):
        print("Uso:")
        print("  python scripts/modo_feira.py on   -> Liga min_containers=1 (GPU + Web sempre quentes, zero cold start na SNCT)")
        print("  python scripts/modo_feira.py off  -> Volta para min_containers=0 (economiza creditos fora do horario da feira)")
        sys.exit(1)

    mode = sys.argv[1].lower()
    env = os.environ.copy()
    env["SIBEM_BOOTH_ALWAYS_ON"] = "1" if mode == "on" else "0"

    label = "ATIVANDO MODO FEIRA (min_containers=1 — GPU sempre quente)" if mode == "on" else "DESATIVANDO MODO FEIRA (min_containers=0 — modo economico)"
    print(label)
    cmd = [str(MODAL_BIN) if MODAL_BIN.is_file() else "modal", "deploy", "modal_gaze.py"]
    res = subprocess.run(cmd, cwd=str(PROJ), env=env)
    if res.returncode != 0:
        sys.exit(res.returncode)

    if mode == "on":
        print("\nAquecendo endpoint da GPU (aguarde ~15-30s se estava dormindo)...")
        try:
            with urllib.request.urlopen("https://nextmarte--sibem-gaze.us-east.modal.run/health", timeout=60) as r:
                print("GPU PRONTA:", r.read().decode("utf-8"))
        except Exception as exc:
            print("Aviso ao aquecer GPU (ela sobe automaticamente em segundos):", exc)
    print("\nConcluido!")


if __name__ == "__main__":
    main()
