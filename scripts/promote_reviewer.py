"""Promote an existing account to reviewer for local development."""

from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("email")
    parser.add_argument("--database", type=Path, default=Path(os.environ.get("LOAN_DATABASE", "data/loan.db")))
    args = parser.parse_args()
    with sqlite3.connect(args.database) as db:
        cursor = db.execute("UPDATE users SET role = 'reviewer' WHERE email = ?", (args.email.strip().lower(),))
        if cursor.rowcount != 1:
            raise SystemExit("No unique account found for that email.")
        db.commit()
    print(f"Reviewer role granted to {args.email.strip().lower()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
