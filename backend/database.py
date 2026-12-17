"""SQLite persistence layer for PubMedQA predictions and evaluation feedback."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from backend.schemas import PredictionRecord, PubMedQALabel, StatsResponse

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    context TEXT NOT NULL,
    predicted_answer TEXT NOT NULL CHECK(predicted_answer IN ('yes', 'no', 'maybe')),
    explanation TEXT NOT NULL,
    raw_response TEXT NOT NULL,
    model_id TEXT NOT NULL,
    device TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    max_new_tokens INTEGER NOT NULL,
    ground_truth TEXT CHECK(ground_truth IN ('yes', 'no', 'maybe') OR ground_truth IS NULL),
    reward INTEGER CHECK(reward IN (0, 1) OR reward IS NULL),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at
    ON predictions (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_predictions_answer
    ON predictions (predicted_answer);
"""


def compute_option2_reward(
    predicted_answer: PubMedQALabel,
    ground_truth: PubMedQALabel | None,
) -> int | None:
    """Fixed Option 2 reward function: 1 if final answer is correct, 0 otherwise."""
    if ground_truth is None:
        return None
    return 1 if predicted_answer == ground_truth else 0


class Database:
    """Thin, thread-safe SQLite repository for prediction records."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def init_db(self) -> None:
        """Create the database parent directory and schema if missing."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> PredictionRecord:
        return PredictionRecord(
            id=row["id"],
            question=row["question"],
            context=row["context"],
            predicted_answer=row["predicted_answer"],
            explanation=row["explanation"],
            raw_response=row["raw_response"],
            model_id=row["model_id"],
            device=row["device"],
            latency_ms=row["latency_ms"],
            max_new_tokens=row["max_new_tokens"],
            ground_truth=row["ground_truth"],
            reward=row["reward"],
            created_at=row["created_at"],
        )

    def create_prediction(
        self,
        *,
        question: str,
        context: str,
        predicted_answer: PubMedQALabel,
        explanation: str,
        raw_response: str,
        model_id: str,
        device: str,
        latency_ms: float,
        max_new_tokens: int,
        ground_truth: PubMedQALabel | None = None,
    ) -> PredictionRecord:
        created_at = datetime.now(timezone.utc).isoformat()
        reward = compute_option2_reward(predicted_answer, ground_truth)

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    question,
                    context,
                    predicted_answer,
                    explanation,
                    raw_response,
                    model_id,
                    device,
                    latency_ms,
                    max_new_tokens,
                    ground_truth,
                    reward,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    question,
                    context,
                    predicted_answer,
                    explanation,
                    raw_response,
                    model_id,
                    device,
                    round(latency_ms, 2),
                    max_new_tokens,
                    ground_truth,
                    reward,
                    created_at,
                ),
            )
            record_id = cursor.lastrowid
            row = conn.execute(
                "SELECT * FROM predictions WHERE id = ?",
                (record_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_record(row)

    def get_prediction(self, prediction_id: int) -> PredictionRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM predictions WHERE id = ?",
                (prediction_id,),
            ).fetchone()
            return self._row_to_record(row) if row else None

    def list_predictions(
        self,
        *,
        answer: PubMedQALabel | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[PredictionRecord]]:
        where_clauses: list[str] = []
        params: list[object] = []

        if answer is not None:
            where_clauses.append("predicted_answer = ?")
            params.append(answer)

        if search and search.strip():
            pattern = f"%{search.strip()}%"
            where_clauses.append("(question LIKE ? OR context LIKE ? OR explanation LIKE ?)")
            params.extend([pattern, pattern, pattern])

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        with self._connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM predictions {where_sql}",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0

            rows = conn.execute(
                f"""
                SELECT * FROM predictions
                {where_sql}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

        return total, [self._row_to_record(row) for row in rows]

    def update_feedback(
        self,
        prediction_id: int,
        ground_truth: PubMedQALabel,
    ) -> PredictionRecord | None:
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT predicted_answer FROM predictions WHERE id = ?",
                (prediction_id,),
            ).fetchone()
            if existing is None:
                return None

            reward = compute_option2_reward(existing["predicted_answer"], ground_truth)
            conn.execute(
                """
                UPDATE predictions
                SET ground_truth = ?, reward = ?
                WHERE id = ?
                """,
                (ground_truth, reward, prediction_id),
            )
            row = conn.execute(
                "SELECT * FROM predictions WHERE id = ?",
                (prediction_id,),
            ).fetchone()
            return self._row_to_record(row) if row else None

    def delete_prediction(self, prediction_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM predictions WHERE id = ?",
                (prediction_id,),
            )
            return cursor.rowcount > 0

    def clear_predictions(self) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM predictions")
            return cursor.rowcount

    def count_predictions(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM predictions").fetchone()
            return int(row["cnt"]) if row else 0

    def get_stats(self) -> StatsResponse:
        with self._connect() as conn:
            summary = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency,
                    SUM(CASE WHEN reward IS NOT NULL THEN 1 ELSE 0 END) AS evaluated,
                    COALESCE(SUM(CASE WHEN reward = 1 THEN 1 ELSE 0 END), 0) AS correct
                FROM predictions
                """
            ).fetchone()

            dist_rows = conn.execute(
                """
                SELECT predicted_answer, COUNT(*) AS cnt
                FROM predictions
                GROUP BY predicted_answer
                """
            ).fetchall()

        distribution: dict[PubMedQALabel, int] = {"yes": 0, "no": 0, "maybe": 0}
        for row in dist_rows:
            label = row["predicted_answer"]
            if label in distribution:
                distribution[label] = int(row["cnt"])

        total = int(summary["total"]) if summary else 0
        avg_latency = round(float(summary["avg_latency"]), 2) if summary else 0.0
        evaluated = int(summary["evaluated"] or 0) if summary else 0
        correct = int(summary["correct"] or 0) if summary else 0
        accuracy = round(correct / evaluated, 4) if evaluated > 0 else None

        return StatsResponse(
            total_predictions=total,
            answer_distribution=distribution,
            average_latency_ms=avg_latency,
            evaluated_count=evaluated,
            correct_count=correct,
            accuracy=accuracy,
        )
