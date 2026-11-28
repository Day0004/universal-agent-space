import os
import json
import time
import datetime
import logging
import sqlite3
from typing import Any, Dict, List, Optional, Tuple
import httpx
import config

logger = logging.getLogger("UniversalAgent.DB")


def _convert_py_to_turso_arg(val: Any) -> Dict[str, Any]:
    """Convert Python types to Turso / LibSQL HTTP pipeline typed value."""
    if val is None:
        return {"type": "null"}
    elif isinstance(val, bool):
        return {"type": "integer", "value": "1" if val else "0"}
    elif isinstance(val, int):
        return {"type": "integer", "value": str(val)}
    elif isinstance(val, float):
        return {"type": "float", "value": val}
    elif isinstance(val, (dict, list)):
        return {"type": "text", "value": json.dumps(val, ensure_ascii=False)}
    else:
        return {"type": "text", "value": str(val)}


def _convert_turso_cell_to_py(cell: Dict[str, Any]) -> Any:
    """Convert Turso typed cell value back to Python primitive."""
    if not isinstance(cell, dict):
        return cell
    val_type = cell.get("type")
    raw_val = cell.get("value")
    if val_type == "null":
        return None
    elif val_type == "integer":
        return int(raw_val) if raw_val is not None else 0
    elif val_type == "float":
        return float(raw_val) if raw_val is not None else 0.0
    elif val_type == "text":
        return raw_val
    elif val_type == "blob":
        return raw_val
    return raw_val


class DatabaseManager:
    """
    Turso Cloud SQLite manager with automatic local SQLite fallback.
    Utilizes Turso's official HTTP pipeline API (/v2/pipeline) for high performance,
    async capability, and zero C-dependency cross-platform reliability.
    """

    def __init__(self):
        # Convert libsql:// url to https://.../v2/pipeline
        raw_url = config.TURSO_DB_URL.strip()
        if raw_url.startswith("libsql://"):
            host = raw_url.replace("libsql://", "").split("/")[0]
            self.turso_pipeline_url = f"https://{host}/v2/pipeline"
        elif raw_url.startswith("https://"):
            self.turso_pipeline_url = raw_url if "/v2/pipeline" in raw_url else f"{raw_url.rstrip('/')}/v2/pipeline"
        else:
            self.turso_pipeline_url = raw_url

        self.auth_token = config.TURSO_AUTH_TOKEN.strip()
        self.headers = {
            "Authorization": f"Bearer {self.auth_token}",
            "Content-Type": "application/json",
        }
        self.local_db_path = config.BASE_DIR / "agent_fallback.db"

    async def _execute_turso(self, sql: str, args: List[Any] = None) -> List[Dict[str, Any]]:
        """Execute a single query on Turso Cloud via HTTP pipeline."""
        if args is None:
            args = []
        typed_args = [_convert_py_to_turso_arg(a) for a in args]
        payload = {
            "requests": [
                {
                    "type": "execute",
                    "stmt": {
                        "sql": sql,
                        "args": typed_args,
                    },
                },
                {"type": "close"},
            ]
        }

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                self.turso_pipeline_url,
                headers=self.headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        results = data.get("results", [])
        if not results:
            return []

        first_res = results[0]
        if first_res.get("type") == "error":
            raise RuntimeError(f"Turso Error: {first_res.get('error')}")

        exec_res = first_res.get("response", {}).get("result", {})
        cols = [c["name"] for c in exec_res.get("cols", [])]
        rows = exec_res.get("rows", [])

        parsed_rows = []
        for row in rows:
            row_dict = {}
            for col_name, cell in zip(cols, row):
                row_dict[col_name] = _convert_turso_cell_to_py(cell)
            parsed_rows.append(row_dict)

        return parsed_rows

    def _execute_local(self, sql: str, args: List[Any] = None) -> List[Dict[str, Any]]:
        """Fallback synchronous SQLite executor."""
        if args is None:
            args = []
        with sqlite3.connect(self.local_db_path) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute(sql, args)
            conn.commit()
            if cur.description:
                rows = cur.fetchall()
                return [dict(r) for r in rows]
            return []

    async def execute(self, sql: str, args: List[Any] = None) -> List[Dict[str, Any]]:
        """Execute SQL with Turso cloud primary and local SQLite backup."""
        try:
            return await self._execute_turso(sql, args)
        except Exception as e:
            logger.warning("Turso cloud query failed, using local fallback DB. Error: %s", e)
            return self._execute_local(sql, args)

    async def init_db(self):
        """Initialize required database tables."""
        schemas = [
            """
            CREATE TABLE IF NOT EXISTS users_mapping (
                platform TEXT NOT NULL,
                platform_user_id TEXT NOT NULL,
                master_user_id TEXT NOT NULL,
                nickname TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (platform, platform_user_id)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                master_user_id TEXT NOT NULL,
                persona_id TEXT DEFAULT 'assistant',
                platform TEXT NOT NULL,
                platform_user_id TEXT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                emotion_voice INTEGER DEFAULT 0,
                model_tier TEXT,
                extracted_to_fact INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS user_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                master_user_id TEXT NOT NULL,
                persona_id TEXT DEFAULT 'assistant',
                category TEXT DEFAULT 'general',
                fact TEXT NOT NULL,
                source TEXT DEFAULT 'auto_extracted',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS scheduled_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                master_user_id TEXT NOT NULL,
                persona_id TEXT NOT NULL,
                platform TEXT NOT NULL,
                platform_user_id TEXT,
                task_name TEXT NOT NULL,
                task_type TEXT NOT NULL,
                trigger_time TIMESTAMP NOT NULL,
                recurrence TEXT DEFAULT 'once',
                action_payload TEXT,
                status TEXT DEFAULT 'pending',
                last_run_at TIMESTAMP,
                last_result TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """,
        ]

        for s in schemas:
            await self.execute(s.strip())

        # Safe dynamic migration check for persona_id column & indexes
        try:
            chat_info = await self.execute("PRAGMA table_info(chat_sessions);")
            chat_cols = [c.get("name") for c in chat_info]
            if "persona_id" not in chat_cols:
                await self.execute("ALTER TABLE chat_sessions ADD COLUMN persona_id TEXT DEFAULT 'assistant';")
                logger.info("Migrated chat_sessions: added persona_id column.")

            facts_info = await self.execute("PRAGMA table_info(user_facts);")
            facts_cols = [c.get("name") for c in facts_info]
            if "persona_id" not in facts_cols:
                await self.execute("ALTER TABLE user_facts ADD COLUMN persona_id TEXT DEFAULT 'assistant';")
                logger.info("Migrated user_facts: added persona_id column.")

            await self.execute("CREATE INDEX IF NOT EXISTS idx_chat_sessions_persona ON chat_sessions (master_user_id, persona_id, id);")
            await self.execute("CREATE INDEX IF NOT EXISTS idx_user_facts_persona ON user_facts (master_user_id, persona_id, id);")
            await self.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status_time ON scheduled_tasks (status, trigger_time);")
            await self.execute("CREATE INDEX IF NOT EXISTS idx_tasks_persona ON scheduled_tasks (master_user_id, persona_id, status);")
        except Exception as e:
            logger.warning("Persona migration check notice: %s", e)

        # Ensure default owner binding exists
        await self.execute(
            """
            INSERT OR IGNORE INTO users_mapping (platform, platform_user_id, master_user_id, nickname)
            VALUES (?, ?, ?, ?);
            """,
            ["system", "owner", config.DEFAULT_MASTER_USER, "默认主人"],
        )
        logger.info("Database initialized successfully.")

    async def ping_db(self) -> Tuple[bool, float, str]:
        """Test Turso connection and measure latency."""
        t0 = time.perf_counter()
        try:
            rows = await self._execute_turso("SELECT 1 as ping;")
            latency = (time.perf_counter() - t0) * 1000.0
            if rows and rows[0].get("ping") == 1:
                return True, round(latency, 2), "Turso Cloud SQLite Connected"
            return False, round(latency, 2), "Unexpected ping response"
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000.0
            return False, round(latency, 2), f"Turso Error: {str(e)}"

    async def get_or_create_master_user(
        self,
        platform: str,
        platform_user_id: str,
        nickname: Optional[str] = None
    ) -> str:
        """
        Normalize cross-platform user identity.
        If user is not mapped yet, bind to default 'owner' to share context across QQ and WeChat.
        """
        rows = await self.execute(
            "SELECT master_user_id FROM users_mapping WHERE platform = ? AND platform_user_id = ? LIMIT 1;",
            [platform, platform_user_id],
        )
        if rows:
            return rows[0]["master_user_id"]

        master_id = config.DEFAULT_MASTER_USER
        await self.execute(
            """
            INSERT OR REPLACE INTO users_mapping (platform, platform_user_id, master_user_id, nickname)
            VALUES (?, ?, ?, ?);
            """,
            [platform, platform_user_id, master_id, nickname or f"{platform}_{platform_user_id}"],
        )
        return master_id

    async def bind_user_to_master(
        self,
        platform: str,
        platform_user_id: str,
        master_user_id: str,
        nickname: Optional[str] = None
    ):
        """Explicitly bind a platform account to a specific master identity."""
        await self.execute(
            """
            INSERT OR REPLACE INTO users_mapping (platform, platform_user_id, master_user_id, nickname)
            VALUES (?, ?, ?, ?);
            """,
            [platform, platform_user_id, master_user_id, nickname or f"{platform}_{platform_user_id}"],
        )

    async def list_user_mappings(self) -> List[Dict[str, Any]]:
        """List all platform-to-master bindings."""
        return await self.execute("SELECT * FROM users_mapping ORDER BY created_at DESC;")

    async def save_chat_message(
        self,
        master_user_id: str,
        platform: str,
        role: str,
        content: str,
        emotion_voice: bool = False,
        model_tier: Optional[str] = None,
        platform_user_id: Optional[str] = None,
        persona_id: str = "assistant",
    ) -> int:
        """Save a single conversation turn with strict persona isolation."""
        await self.execute(
            """
            INSERT INTO chat_sessions (
                master_user_id, persona_id, platform, platform_user_id, role, content,
                emotion_voice, model_tier, extracted_to_fact
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0);
            """,
            [
                master_user_id,
                persona_id,
                platform,
                platform_user_id or "",
                role,
                content,
                1 if emotion_voice else 0,
                model_tier or "",
            ],
        )
        # Fetch newest id
        res = await self.execute(
            "SELECT id FROM chat_sessions WHERE master_user_id = ? AND persona_id = ? ORDER BY id DESC LIMIT 1;",
            [master_user_id, persona_id],
        )
        return res[0]["id"] if res else 0

    async def get_sliding_window_history(
        self,
        master_user_id: str,
        rounds: int = 10,
        persona_id: str = "assistant",
    ) -> List[Dict[str, Any]]:
        """
        Fetch exact 10-round sliding window (up to 20 messages) in chronological order
        isolated to the specified persona.
        """
        limit = max(1, rounds * 2)
        sql = """
        SELECT id, persona_id, role, content, emotion_voice, model_tier, platform, created_at
        FROM (
            SELECT * FROM chat_sessions
            WHERE master_user_id = ? AND persona_id = ?
            ORDER BY id DESC
            LIMIT ?
        )
        ORDER BY id ASC;
        """
        return await self.execute(sql, [master_user_id, persona_id, limit])

    async def get_total_message_count(self, master_user_id: str, persona_id: Optional[str] = None) -> int:
        """Count total conversation turns for this master user (optionally filtered by persona)."""
        if persona_id:
            rows = await self.execute(
                "SELECT COUNT(*) as cnt FROM chat_sessions WHERE master_user_id = ? AND persona_id = ?;",
                [master_user_id, persona_id],
            )
        else:
            rows = await self.execute(
                "SELECT COUNT(*) as cnt FROM chat_sessions WHERE master_user_id = ?;",
                [master_user_id],
            )
        return rows[0]["cnt"] if rows else 0

    async def get_unextracted_overflow_messages(
        self,
        master_user_id: str,
        keep_rounds: int = 10,
        persona_id: str = "assistant",
    ) -> List[Dict[str, Any]]:
        """
        Retrieve older messages that slid out of the 10-round window (20 messages)
        and have not yet been extracted into long-term facts for this specific persona.
        """
        keep_count = keep_rounds * 2
        sql = """
        SELECT id, persona_id, role, content, created_at
        FROM chat_sessions
        WHERE master_user_id = ?
          AND persona_id = ?
          AND extracted_to_fact = 0
          AND id NOT IN (
              SELECT id FROM chat_sessions
              WHERE master_user_id = ? AND persona_id = ?
              ORDER BY id DESC
              LIMIT ?
          )
        ORDER BY id ASC
        LIMIT 30;
        """
        return await self.execute(sql, [master_user_id, persona_id, master_user_id, persona_id, keep_count])

    async def mark_messages_extracted(self, message_ids: List[int]):
        """Mark processed messages as extracted so they won't be reprocessed."""
        if not message_ids:
            return
        placeholders = ",".join("?" for _ in message_ids)
        sql = f"UPDATE chat_sessions SET extracted_to_fact = 1 WHERE id IN ({placeholders});"
        await self.execute(sql, message_ids)

    async def save_user_facts(
        self,
        master_user_id: str,
        facts: List[str],
        category: str = "general",
        source: str = "auto_extracted",
        persona_id: str = "assistant",
    ):
        """Save extracted long-term facts isolated to a specific persona with deduplication."""
        if not facts:
            return
        existing = await self.get_user_facts(master_user_id, persona_id=persona_id, limit=200)
        existing_facts_set = {f["fact"].strip().lower() for f in existing}

        for fact in facts:
            clean_fact = fact.strip().lstrip("-*• ").strip()
            if not clean_fact or len(clean_fact) < 2:
                continue
            if clean_fact.lower() in existing_facts_set:
                continue
            await self.execute(
                """
                INSERT INTO user_facts (master_user_id, persona_id, category, fact, source)
                VALUES (?, ?, ?, ?, ?);
                """,
                [master_user_id, persona_id, category, clean_fact, source],
            )
            existing_facts_set.add(clean_fact.lower())

    async def get_user_facts(
        self,
        master_user_id: str,
        persona_id: str = "assistant",
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        """Fetch long-term facts strictly isolated to this persona."""
        sql = """
        SELECT id, persona_id, category, fact, source, created_at
        FROM user_facts
        WHERE master_user_id = ? AND persona_id = ?
        ORDER BY id DESC
        LIMIT ?;
        """
        return await self.execute(sql, [master_user_id, persona_id, limit])

    async def delete_user_fact(self, fact_id: int):
        """Delete a specific fact entry."""
        await self.execute("DELETE FROM user_facts WHERE id = ?;", [fact_id])

    async def clear_chat_history(self, master_user_id: str, persona_id: Optional[str] = None):
        """Clear short-term chat history for a specific persona or all personas."""
        if persona_id:
            await self.execute(
                "DELETE FROM chat_sessions WHERE master_user_id = ? AND persona_id = ?;",
                [master_user_id, persona_id],
            )
        else:
            await self.execute(
                "DELETE FROM chat_sessions WHERE master_user_id = ?;",
                [master_user_id],
            )

    # -------------------------------------------------------------
    # Scheduled Tasks Management (Strictly Isolated by Persona)
    # -------------------------------------------------------------
    @staticmethod
    def _normalize_trigger_time(trigger_time: str, recurrence: str = "once") -> str:
        """Ensure trigger_time is formatted cleanly and never stuck in the past (especially from LLM history dates)."""
        clean_str = (trigger_time or "").strip().replace("T", " ")
        if len(clean_str) == 16:  # YYYY-MM-DD HH:MM
            clean_str += ":00"
        local_now = config.get_local_now().replace(tzinfo=None, microsecond=0)
        try:
            dt = datetime.datetime.strptime(clean_str[:19], "%Y-%m-%d %H:%M:%S")
        except Exception:
            # Fallback to 1 hour ahead in local time if unparseable
            return (local_now + datetime.timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")

        if recurrence == "daily" or dt < (local_now - datetime.timedelta(minutes=5)):
            if dt <= local_now:
                # Snap hallucinated past year/month/day to today/tomorrow while preserving intended HH:MM:SS
                snapped = local_now.replace(hour=dt.hour, minute=dt.minute, second=dt.second, microsecond=0)
                if snapped <= local_now:
                    snapped += datetime.timedelta(days=1)
                return snapped.strftime("%Y-%m-%d %H:%M:%S")
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    async def create_scheduled_task(
        self,
        master_user_id: str,
        persona_id: str,
        platform: str,
        platform_user_id: str,
        task_name: str,
        task_type: str,
        trigger_time: str,
        recurrence: str = "once",
        action_payload: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Create or deduplicate a scheduled task isolated to a specific persona."""
        norm_trigger = self._normalize_trigger_time(trigger_time, recurrence)
        payload_str = json.dumps(action_payload or {}, ensure_ascii=False)

        # Deduplicate daily tasks at the exact same HH:MM for the same persona
        if recurrence == "daily":
            hhmm = norm_trigger[11:16]
            existing = await self.execute(
                """
                SELECT id, trigger_time FROM scheduled_tasks
                WHERE master_user_id = ? AND persona_id = ? AND status = 'pending' AND recurrence = 'daily';
                """,
                [master_user_id, persona_id],
            )
            for row in existing:
                if str(row.get("trigger_time", ""))[11:16] == hhmm:
                    await self.execute(
                        """
                        UPDATE scheduled_tasks
                        SET task_name = ?, task_type = ?, trigger_time = ?, platform = ?,
                            platform_user_id = ?, action_payload = ?
                        WHERE id = ?;
                        """,
                        [task_name, task_type, norm_trigger, platform, platform_user_id or "", payload_str, row["id"]],
                    )
                    logger.info("Deduplicated daily task [id=%s, persona=%s] at %s", row["id"], persona_id, norm_trigger)
                    return int(row["id"])

        await self.execute(
            """
            INSERT INTO scheduled_tasks (
                master_user_id, persona_id, platform, platform_user_id,
                task_name, task_type, trigger_time, recurrence, action_payload, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending');
            """,
            [
                master_user_id,
                persona_id,
                platform,
                platform_user_id or "",
                task_name,
                task_type,
                norm_trigger,
                recurrence,
                payload_str,
            ],
        )
        res = await self.execute(
            "SELECT id FROM scheduled_tasks WHERE master_user_id = ? AND persona_id = ? ORDER BY id DESC LIMIT 1;",
            [master_user_id, persona_id],
        )
        return res[0]["id"] if res else 0

    async def cancel_scheduled_tasks(
        self,
        master_user_id: str,
        persona_id: str,
        keyword: Optional[str] = None,
    ) -> int:
        """Cancel pending scheduled tasks strictly for this persona."""
        if keyword and keyword.strip():
            kw = f"%{keyword.strip()}%"
            rows = await self.execute(
                "SELECT id FROM scheduled_tasks WHERE master_user_id = ? AND persona_id = ? AND status = 'pending' AND task_name LIKE ?;",
                [master_user_id, persona_id, kw],
            )
            await self.execute(
                "UPDATE scheduled_tasks SET status = 'cancelled', last_result = '用户通过对话取消' WHERE master_user_id = ? AND persona_id = ? AND status = 'pending' AND task_name LIKE ?;",
                [master_user_id, persona_id, kw],
            )
            return len(rows)
        rows = await self.execute(
            "SELECT id FROM scheduled_tasks WHERE master_user_id = ? AND persona_id = ? AND status = 'pending';",
            [master_user_id, persona_id],
        )
        await self.execute(
            "UPDATE scheduled_tasks SET status = 'cancelled', last_result = '用户通过对话取消' WHERE master_user_id = ? AND persona_id = ? AND status = 'pending';",
            [master_user_id, persona_id],
        )
        return len(rows)

    async def get_due_scheduled_tasks(self, now_str: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fetch tasks whose trigger_time is <= now and status is 'pending'."""
        if not now_str:
            now_str = config.get_local_now_str()
        sql = """
        SELECT id, master_user_id, persona_id, platform, platform_user_id,
               task_name, task_type, trigger_time, recurrence, action_payload, status
        FROM scheduled_tasks
        WHERE status = 'pending' AND trigger_time <= ?
        ORDER BY trigger_time ASC
        LIMIT 10;
        """
        rows = await self.execute(sql, [now_str])
        for r in rows:
            if isinstance(r.get("action_payload"), str):
                try:
                    r["action_payload"] = json.loads(r["action_payload"])
                except Exception:
                    pass
        return rows

    async def get_scheduled_tasks(
        self,
        master_user_id: str = "owner",
        persona_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Fetch scheduled tasks (optionally filtered by persona)."""
        if persona_id:
            sql = """
            SELECT id, master_user_id, persona_id, platform, platform_user_id,
                   task_name, task_type, trigger_time, recurrence, action_payload,
                   status, last_run_at, last_result, created_at
            FROM scheduled_tasks
            WHERE master_user_id = ? AND persona_id = ?
            ORDER BY trigger_time DESC
            LIMIT ?;
            """
            rows = await self.execute(sql, [master_user_id, persona_id, limit])
        else:
            sql = """
            SELECT id, master_user_id, persona_id, platform, platform_user_id,
                   task_name, task_type, trigger_time, recurrence, action_payload,
                   status, last_run_at, last_result, created_at
            FROM scheduled_tasks
            WHERE master_user_id = ?
            ORDER BY trigger_time DESC
            LIMIT ?;
            """
            rows = await self.execute(sql, [master_user_id, limit])
        for r in rows:
            if isinstance(r.get("action_payload"), str):
                try:
                    r["action_payload"] = json.loads(r["action_payload"])
                except Exception:
                    pass
        return rows

    async def update_scheduled_task_status(
        self,
        task_id: int,
        status: str,
        last_result: Optional[str] = None,
        next_trigger_time: Optional[str] = None,
    ):
        """Update task execution status and optionally advance next_trigger_time for recurring tasks."""
        now_str = config.get_local_now_str()
        if next_trigger_time:
            await self.execute(
                """
                UPDATE scheduled_tasks
                SET status = 'pending', trigger_time = ?, last_run_at = ?, last_result = ?
                WHERE id = ?;
                """,
                [next_trigger_time, now_str, last_result or "", task_id],
            )
        else:
            await self.execute(
                """
                UPDATE scheduled_tasks
                SET status = ?, last_run_at = ?, last_result = ?
                WHERE id = ?;
                """,
                [status, now_str, last_result or "", task_id],
            )

    async def delete_scheduled_task(self, task_id: int):
        """Delete a scheduled task."""
        await self.execute("DELETE FROM scheduled_tasks WHERE id = ?;", [task_id])


# Global Database Instance
db = DatabaseManager()
