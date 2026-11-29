"""Sample Linux service processes and retain a rolling resource history."""
from contextlib import closing
from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
import time

from .collector_groups import current_deployment
from .service_process import find_service
from .worker_socket import worker_socket

PERIODS = {"1h": 3600, "8h": 28800, "24h": 86400, "7d": 604800}
SAMPLE_INTERVAL = 30
TICKS_PER_SECOND = os.sysconf("SC_CLK_TCK")
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


@dataclass(frozen=True)
class ProcessSample:
    started: int
    cpu_seconds: float
    rss_bytes: int


def process_sample(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat[stat.rindex(")") + 2:].split()
        return ProcessSample(
            int(fields[19]),
            (int(fields[11]) + int(fields[12])) / TICKS_PER_SECOND,
            max(0, int(fields[21])) * PAGE_SIZE,
        )
    except (OSError, IndexError, ValueError):
        return None


def collector_series(layout_id, group):
    return f"collector:{layout_id}:{group}"


class ServiceMetrics:
    def __init__(self, root, data):
        self.root = root
        self.data = data
        self.path = data / "service-metrics.sqlite3"
        self.previous = {}
        self.latest = {}

    def connect(self):
        return sqlite3.connect(self.path, timeout=3)

    def initialize(self):
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS samples (
                service TEXT NOT NULL, sampled_at INTEGER NOT NULL, cpu_percent REAL, rss_bytes INTEGER NOT NULL,
                PRIMARY KEY(service, sampled_at)
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS samples_age ON samples(sampled_at)")

    def sample(self):
        layout, _, _, groups = current_deployment(self.data)
        processes = {"web": os.getpid()}
        for group in groups:
            proc, _ = find_service(self.root, socket=worker_socket(self.data, group, layout))
            if proc is not None:
                processes[collector_series(layout, group)] = int(proc.name)
        now, elapsed = int(time.time()), time.monotonic()
        previous, latest, records = {}, {}, []
        for key, pid in processes.items():
            item = process_sample(pid)
            if not item:
                continue
            identity = pid, item.started
            prior = self.previous.get(identity)
            cpu_percent = None
            if prior and elapsed > prior[0] and item.cpu_seconds >= prior[1]:
                cpu_percent = round(100 * (item.cpu_seconds - prior[1]) / (elapsed - prior[0]), 2)
            previous[identity] = elapsed, item.cpu_seconds
            latest[identity] = now, cpu_percent
            records.append((key, now, cpu_percent, item.rss_bytes))
        with closing(self.connect()) as db, db:
            db.executemany("INSERT OR REPLACE INTO samples VALUES(?,?,?,?)", records)
            db.execute("DELETE FROM samples WHERE sampled_at < ?", (now - PERIODS["7d"],))
        self.previous, self.latest = previous, latest

    def usage(self, pid):
        empty = {"uptime_seconds": None, "cpu_percent": None, "rss_bytes": None}
        sample = process_sample(pid) if pid is not None else None
        if not sample:
            return empty
        try:
            uptime = float(Path("/proc/uptime").read_text().split()[0]) - sample.started / TICKS_PER_SECOND
        except (OSError, IndexError, ValueError):
            uptime = None
        measured_at, cpu = self.latest.get((pid, sample.started), (0, None))
        return {"uptime_seconds": max(0, int(uptime)) if uptime is not None else None,
                "cpu_percent": cpu if time.time() - measured_at <= 2 * SAMPLE_INTERVAL else None,
                "rss_bytes": sample.rss_bytes}

    def history(self, service, period):
        end = int(time.time())
        start = end - PERIODS[period]
        bucket = max(SAMPLE_INTERVAL, (end - start + 239) // 240)
        with closing(self.connect()) as db:
            points = db.execute("""SELECT MAX(sampled_at), ROUND(AVG(cpu_percent), 2), CAST(AVG(rss_bytes) AS INTEGER)
                                    FROM samples WHERE service=? AND sampled_at BETWEEN ? AND ?
                                    GROUP BY (sampled_at - ?) / ? ORDER BY 1""",
                                (service, start, end, start, bucket)).fetchall()
        return {"start": start, "end": end, "bucket_seconds": bucket, "points": points}
