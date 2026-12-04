"""Allocate replayable native episode seeds for one evaluation directory."""
import json
import secrets
import sqlite3

from .dynamic_scenes import QUALIFIED_SHOTS


def automatic_seed(task,run_directory):
    if task!='goalkeeper':
        return secrets.randbelow(2**31)
    # Concurrent launches share a shuffled deck. The seed itself contains the
    # selected index, so replay on another machine never needs this database.
    size=len(QUALIFIED_SHOTS)
    bank=json.dumps(QUALIFIED_SHOTS)
    with sqlite3.connect(run_directory/'.goalkeeper_draws.sqlite3',timeout=30) as db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS deck (bank TEXT PRIMARY KEY, remaining TEXT, previous INTEGER)')
        row=db.execute('SELECT remaining, previous FROM deck WHERE bank=?',(bank,)).fetchone()
        remaining,previous=(json.loads(row[0]),row[1]) if row else ([],None)
        if not remaining:
            remaining=list(range(size))
            secrets.SystemRandom().shuffle(remaining)
            if remaining[-1]==previous:
                remaining[0],remaining[-1]=remaining[-1],remaining[0]
        index=remaining.pop()
        db.execute('INSERT OR REPLACE INTO deck VALUES (?,?,?)',(bank,json.dumps(remaining),index))
    return index+size*secrets.randbelow(1+(2**31-1-index)//size)
