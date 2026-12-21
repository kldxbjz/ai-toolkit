"""Operate an isolated local AI Toolkit Job. Never send OS signals."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

FLAGS = {"save": "save_now=1", "preview": "sample_now=1", "stop": "stop=1",
         "save-stop": "save_now=1,stop=1", "requeue": "return_to_queue=1"}


def control(database, job, action):
    database = Path(database).resolve()
    if not job.strip():
        raise ValueError("A non-empty job ID is required")
    if action == "init":
        database.parent.mkdir(parents=True, exist_ok=True)
        # The standalone schema is not a migration of a Web UI database.
        database.touch(exist_ok=False)
    with closing(sqlite3.connect(database.as_uri() + "?mode=rw", uri=True, timeout=15)) as c, c:
        c.row_factory = sqlite3.Row
        if action == "init":
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("""CREATE TABLE Job (
                id TEXT PRIMARY KEY, status TEXT, info TEXT DEFAULT '', step INTEGER DEFAULT 0,
                speed_string TEXT DEFAULT '', stop INTEGER DEFAULT 0, return_to_queue INTEGER DEFAULT 0,
                save_now INTEGER DEFAULT 0, sample_now INTEGER DEFAULT 0)""")
            c.execute("INSERT INTO Job(id,status) VALUES(?, 'queued')", (job,))
        elif action in FLAGS:
            result = c.execute("UPDATE Job SET " + FLAGS[action] +
                               " WHERE id=? AND status IN ('queued','running')", (job,))
            if result.rowcount != 1:
                raise ValueError("Missing or inactive job")
        elif action != "status":
            raise ValueError("Unknown action")
        row = c.execute("SELECT id,status,info,step,save_now,sample_now,stop,return_to_queue "
                        "FROM Job WHERE id=?", (job,)).fetchone()
        if row is None:
            raise ValueError("No such job")
        return dict(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("job")
    parser.add_argument("action", choices=["init", "status", *FLAGS])
    args = parser.parse_args()
    print(json.dumps(control(args.database, args.job, args.action), ensure_ascii=False))
