"""First-run CLI to initialize the first Argus local admin account interactively (no default password)."""

from __future__ import annotations

import getpass
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "platform"), str(REPO_ROOT / "platform" / "libs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from argus_common.config import get_settings
from argus_common.schemas import AuditLogRecord
from argus_common.security import hash_password
from argus_common.storage import StateStore


def main() -> None:
    cfg = get_settings()
    db_path = (REPO_ROOT / cfg.local_data_dir) / "argus.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = StateStore(db_path)

    if store.count_users() > 0:
        print("Users already exist in Argus database. Sign in as admin to create additional accounts.")
        raise SystemExit(1)

    username = input("First-run Admin username [admin]: ").strip() or "admin"
    pw1 = getpass.getpass("Admin password (min 8 chars): ")
    pw2 = getpass.getpass("Confirm password: ")
    if pw1 != pw2:
        print("Error: Passwords do not match.")
        raise SystemExit(1)
    pw_hash = hash_password(pw1)
    store.create_user(username, pw_hash, "admin")
    store.append_audit_log(
        AuditLogRecord(
            actor_id=username,
            action="admin_bootstrapped_cli",
            resource_type="user",
            resource_id=username,
        )
    )
    print(f"Created initial admin account '{username}' (Argon2id hashed) in {db_path}.")


if __name__ == "__main__":
    main()
