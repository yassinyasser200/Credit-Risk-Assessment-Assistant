import os
from pathlib import Path

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "agent_test_log.jsonl"

os.environ["AGENT_LOG"] = str(LOG_FILE)
LOG_FILE.write_text("", encoding="utf-8")
