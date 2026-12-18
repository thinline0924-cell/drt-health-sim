"""画面から計算を動かす。同時に動かすのは1つだけ。出力は outputs/_app_logs/ に書き、画面はその最後の行を読む。"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .data import OUTPUTS, ROOT

LOGS = OUTPUTS / "_app_logs"
WHAT_NAMES = {"run": "実験の計算", "estimate": "計算時間の見積もり", "figures": "表と図の作り直し",
              "realistic": "現実的な規模の計算"}
PARTS = {"all": "base,sensitivity,fleet", "base": "base", "sensitivity": "sensitivity", "fleet": "fleet"}


class Runner:
    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.what = ""
        self.log: Path | None = None
        self.started = 0.0
        self.ended: float | None = None
        self.code: int | None = None
        self._lock = threading.Lock()

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, what: str, *, parts: str = "all", method: str = "tabu", jobs: int = 2, new: bool = False,
              folder: str = "") -> dict:
        if what not in WHAT_NAMES:
            raise ValueError("その計算はありません")
        with self._lock:
            if self.running():
                raise ValueError(f"いまは「{WHAT_NAMES[self.what]}」が動いています。終わるか止めてからにしてください")
            cmd = [sys.executable, "-m", "drtsim.experiment", what]
            if what == "realistic":     # 実績に合わせた登録の割合 × 2〜5台（PLAN 10章）。止めても続きから
                cmd = [sys.executable, "-m", "drtsim.realistic", "run",
                       "--jobs", str(max(1, min(int(jobs), os.cpu_count() or 1)))]
            elif what in ("run", "estimate"):
                if method not in ("tabu", "insertion"):
                    raise ValueError("配車の方法が正しくありません")
                cmd += ["--method", method, "--jobs", str(max(1, min(int(jobs), os.cpu_count() or 1)))]
            if what == "run":
                if parts not in PARTS:
                    raise ValueError("回す部分が正しくありません")
                cmd += ["--only", PARTS[parts]]
                if new:
                    cmd.append("--new")
            if what == "figures" and folder:
                cmd += ["--folder", folder]
            LOGS.mkdir(parents=True, exist_ok=True)
            self.log = LOGS / f"{time.strftime('%Y%m%d_%H%M%S')}_{what}.log"
            env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
            # 同じ黒い窓につなぐ：窓を閉じると計算も止まる（続きから再開できる）
            with open(self.log, "w", encoding="utf-8") as f:
                f.write(" ".join(cmd[1:]) + "\n")
                f.flush()
                self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
            self.what, self.started, self.ended, self.code = what, time.time(), None, None
            threading.Thread(target=self._wait, args=(self.proc,), daemon=True).start()
            return self.status()

    def _wait(self, proc: subprocess.Popen):
        code = proc.wait()
        if proc is self.proc:
            self.ended, self.code = time.time(), code

    def stop(self) -> dict:
        with self._lock:
            if self.running():
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        return self.status()

    def status(self, n_lines: int = 14) -> dict:
        lines: list[str] = []
        if self.log and self.log.exists():
            text = self.log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
            lines = [ln for ln in text.split("\n") if ln.strip()][-n_lines:]
        return {"running": self.running(), "what": self.what, "what_name": WHAT_NAMES.get(self.what, ""),
                "started": self.started or None, "ended": self.ended, "code": self.code, "lines": lines,
                "cpu": os.cpu_count() or 1}


RUNNER = Runner()
