import os
import psycopg2
import psycopg2.extras
from contextlib import contextmanager
from dotenv import load_dotenv

load_dotenv()


def get_connection():
    return psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", "5432")),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        dbname=os.getenv("DB_NAME"),
        sslmode=os.getenv("DB_SSLMODE", "require"),
        cursor_factory=psycopg2.extras.RealDictCursor,
    )


@contextmanager
def db_cursor():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            yield cur
        conn.commit()
    finally:
        conn.close()


def fetch_board_members(board_id: int) -> list[dict]:
    with db_cursor() as cur:
        cur.execute("""
            SELECT
                bm.user_id,
                COALESCE(e.id, 0)          AS employee_id,
                COALESCE(e.full_name, '')  AS full_name,
                COALESCE(e.email, '')      AS email,
                COALESCE(e.photo, '')      AS photo,
                bm.role
            FROM board_members bm
            LEFT JOIN employees e ON e.user_id = bm.user_id
            WHERE bm.board_id = %s
            ORDER BY bm.joined_at
        """, (board_id,))
        return [dict(r) for r in cur.fetchall()]


def fetch_member_workload(board_id: int) -> list[dict]:
    """Active (non-done) tasks per employee on this board."""
    with db_cursor() as cur:
        cur.execute("""
            SELECT
                t.developer_id AS user_id,
                COUNT(*)       AS active_tasks,
                SUM(CASE WHEN d.code = 'hard'      THEN 1 ELSE 0 END) AS hard_active,
                SUM(CASE WHEN d.code = 'very_hard' THEN 1 ELSE 0 END) AS very_hard_active
            FROM tasks t
            JOIN statuses s ON s.id = t.status_id
            LEFT JOIN difficulties d ON d.id = t.difficulty_id
            WHERE t.board_id = %s
              AND s.code NOT IN ('done')
              AND t.developer_id IS NOT NULL
            GROUP BY t.developer_id
        """, (board_id,))
        return [dict(r) for r in cur.fetchall()]


def fetch_member_performance(board_id: int) -> list[dict]:
    """Completed vs total assigned tasks per employee on this board."""
    with db_cursor() as cur:
        cur.execute("""
            SELECT
                t.developer_id AS user_id,
                COUNT(*)       AS total_assigned,
                SUM(CASE WHEN s.code = 'done' THEN 1 ELSE 0 END) AS completed,
                SUM(CASE WHEN s.code = 'done' AND d.code IN ('hard','very_hard') THEN 1 ELSE 0 END) AS hard_completed,
                COALESCE(AVG(t.time_spent) FILTER (WHERE s.code = 'done'), 0) AS avg_time_spent
            FROM tasks t
            JOIN statuses s ON s.id = t.status_id
            LEFT JOIN difficulties d ON d.id = t.difficulty_id
            WHERE t.board_id = %s
              AND t.developer_id IS NOT NULL
            GROUP BY t.developer_id
        """, (board_id,))
        return [dict(r) for r in cur.fetchall()]


def fetch_global_performance(user_ids: list[int]) -> list[dict]:
    """Global stats across all boards for given user IDs."""
    if not user_ids:
        return []
    with db_cursor() as cur:
        cur.execute("""
            SELECT
                t.developer_id AS user_id,
                COUNT(*)       AS total_assigned_global,
                SUM(CASE WHEN s.code = 'done' THEN 1 ELSE 0 END) AS completed_global,
                SUM(CASE WHEN s.code = 'done' AND d.code IN ('hard','very_hard') THEN 1 ELSE 0 END) AS hard_completed_global
            FROM tasks t
            JOIN statuses s ON s.id = t.status_id
            LEFT JOIN difficulties d ON d.id = t.difficulty_id
            WHERE t.developer_id = ANY(%s)
            GROUP BY t.developer_id
        """, (user_ids,))
        return [dict(r) for r in cur.fetchall()]


def fetch_contribution_scores(employee_ids: list[int]) -> list[dict]:
    """Sum of contribution points from employee_contributions."""
    if not employee_ids:
        return []
    with db_cursor() as cur:
        cur.execute("""
            SELECT
                ec.employee_id,
                SUM(ec.count) AS total_score,
                COUNT(DISTINCT ec.date) AS active_days,
                MAX(ec.count) AS peak_day
            FROM employee_contributions ec
            WHERE ec.employee_id = ANY(%s)
            GROUP BY ec.employee_id
        """, (employee_ids,))
        return [dict(r) for r in cur.fetchall()]


def fetch_tester_stats(board_id: int) -> list[dict]:
    """Testing history for members on this board."""
    with db_cursor() as cur:
        cur.execute("""
            SELECT
                t.tester_id AS user_id,
                COUNT(*) AS tests_assigned,
                SUM(CASE WHEN s.code = 'done' THEN 1 ELSE 0 END) AS tests_on_done_tasks
            FROM tasks t
            JOIN statuses s ON s.id = t.status_id
            WHERE t.board_id = %s AND t.tester_id IS NOT NULL
            GROUP BY t.tester_id
        """, (board_id,))
        return [dict(r) for r in cur.fetchall()]


def fetch_comment_activity(board_id: int, user_ids: list[int]) -> list[dict]:
    """Comment count per user on this board's tasks."""
    if not user_ids:
        return []
    with db_cursor() as cur:
        cur.execute("""
            SELECT
                c.author_id AS user_id,
                COUNT(*) AS comment_count
            FROM comments c
            JOIN tasks t ON t.id = c.task_id
            WHERE t.board_id = %s AND c.author_id = ANY(%s)
            GROUP BY c.author_id
        """, (board_id, user_ids))
        return [dict(r) for r in cur.fetchall()]


def fetch_burnout_data(board_id: int) -> list[dict]:
    """Per-member burnout signals using subqueries to avoid Cartesian products."""
    with db_cursor() as cur:
        cur.execute("""
            WITH members AS (
                SELECT bm.user_id, COALESCE(e.id, 0) AS employee_id,
                       COALESCE(e.full_name, '') AS full_name
                FROM board_members bm
                LEFT JOIN employees e ON e.user_id = bm.user_id
                WHERE bm.board_id = %s
            ),
            task_stats AS (
                SELECT
                    t.developer_id AS user_id,
                    COUNT(*) FILTER (WHERE s.code != 'done') AS active_tasks,
                    COUNT(*) FILTER (WHERE s.code != 'done' AND d.code IN ('hard','very_hard')) AS hard_active,
                    COUNT(*) AS total_assigned,
                    COUNT(*) FILTER (WHERE s.code = 'done') AS completed,
                    COUNT(*) FILTER (WHERE t.created_at >= NOW() - INTERVAL '14 days') AS recent_tasks,
                    COALESCE(AVG(t.time_spent) FILTER (WHERE s.code = 'done'), 0) AS avg_time_spent
                FROM tasks t
                JOIN statuses s ON s.id = t.status_id
                LEFT JOIN difficulties d ON d.id = t.difficulty_id
                WHERE t.board_id = %s AND t.developer_id IS NOT NULL
                GROUP BY t.developer_id
            ),
            chat_stats AS (
                SELECT author_id AS user_id, COUNT(*) AS chat_messages
                FROM board_chat_messages
                WHERE board_id = %s
                GROUP BY author_id
            )
            SELECT
                m.user_id, m.employee_id, m.full_name,
                COALESCE(ts.active_tasks, 0)   AS active_tasks,
                COALESCE(ts.hard_active, 0)    AS hard_active,
                COALESCE(ts.total_assigned, 0) AS total_assigned,
                COALESCE(ts.completed, 0)      AS completed,
                COALESCE(ts.recent_tasks, 0)   AS recent_tasks,
                COALESCE(ts.avg_time_spent, 0) AS avg_time_spent,
                COALESCE(cs.chat_messages, 0)  AS chat_messages
            FROM members m
            LEFT JOIN task_stats ts ON ts.user_id = m.user_id
            LEFT JOIN chat_stats cs ON cs.user_id = m.user_id
            ORDER BY active_tasks DESC
        """, (board_id, board_id, board_id))
        return [dict(r) for r in cur.fetchall()]


def fetch_promotion_data(board_id: int) -> list[dict]:
    """Per-member promotion signals using subqueries to avoid Cartesian products."""
    with db_cursor() as cur:
        cur.execute("""
            WITH members AS (
                SELECT bm.user_id, COALESCE(e.id, 0) AS employee_id,
                       COALESCE(e.full_name, '') AS full_name
                FROM board_members bm
                LEFT JOIN employees e ON e.user_id = bm.user_id
                WHERE bm.board_id = %s
            ),
            task_stats AS (
                SELECT
                    t.developer_id AS user_id,
                    COUNT(*) AS total_assigned,
                    COUNT(*) FILTER (WHERE s.code = 'done') AS completed,
                    COUNT(*) FILTER (WHERE s.code = 'done' AND d.code IN ('hard','very_hard')) AS hard_completed,
                    COALESCE(AVG(t.time_spent) FILTER (WHERE s.code = 'done'), 0) AS avg_time_spent_done
                FROM tasks t
                JOIN statuses s ON s.id = t.status_id
                LEFT JOIN difficulties d ON d.id = t.difficulty_id
                WHERE t.board_id = %s AND t.developer_id IS NOT NULL
                GROUP BY t.developer_id
            ),
            reporter_stats AS (
                SELECT reporter_id AS user_id,
                       COUNT(*) FILTER (WHERE developer_id IS DISTINCT FROM reporter_id) AS tasks_created_for_others
                FROM tasks
                WHERE board_id = %s
                GROUP BY reporter_id
            ),
            comment_stats AS (
                SELECT c.author_id AS user_id, COUNT(*) AS comment_count
                FROM comments c
                JOIN tasks t ON t.id = c.task_id
                WHERE t.board_id = %s
                GROUP BY c.author_id
            ),
            chat_stats AS (
                SELECT author_id AS user_id, COUNT(*) AS chat_messages
                FROM board_chat_messages WHERE board_id = %s
                GROUP BY author_id
            ),
            contrib_stats AS (
                SELECT ec.employee_id,
                       COALESCE(SUM(ec.count), 0) AS contribution_score,
                       COUNT(DISTINCT ec.date)     AS active_days
                FROM employee_contributions ec
                GROUP BY ec.employee_id
            )
            SELECT
                m.user_id, m.employee_id, m.full_name,
                COALESCE(ts.total_assigned, 0)            AS total_assigned,
                COALESCE(ts.completed, 0)                 AS completed,
                COALESCE(ts.hard_completed, 0)            AS hard_completed,
                COALESCE(ts.avg_time_spent_done, 0)       AS avg_time_spent_done,
                COALESCE(rs.tasks_created_for_others, 0)  AS tasks_created_for_others,
                COALESCE(cs.comment_count, 0)             AS comment_count,
                COALESCE(ch.chat_messages, 0)             AS chat_messages,
                COALESCE(co.contribution_score, 0)        AS contribution_score,
                COALESCE(co.active_days, 0)               AS active_days
            FROM members m
            LEFT JOIN task_stats ts ON ts.user_id = m.user_id
            LEFT JOIN reporter_stats rs ON rs.user_id = m.user_id
            LEFT JOIN comment_stats cs ON cs.user_id = m.user_id
            LEFT JOIN chat_stats ch ON ch.user_id = m.user_id
            LEFT JOIN contrib_stats co ON co.employee_id = m.employee_id
        """, (board_id, board_id, board_id, board_id, board_id))
        return [dict(r) for r in cur.fetchall()]


def fetch_task_for_estimate(task_id: int) -> dict | None:
    """Fetch task details needed for time estimation."""
    with db_cursor() as cur:
        cur.execute("""
            SELECT
                t.id, t.title, t.description,
                t.time_spent, t.board_id,
                s.code  AS status_code,
                p.name  AS priority_name,
                d.code  AS difficulty_code,
                d.name  AS difficulty_name,
                COALESCE(e.full_name, '') AS assignee_name
            FROM tasks t
            LEFT JOIN statuses    s ON s.id = t.status_id
            LEFT JOIN priorities  p ON p.id = t.priority_id
            LEFT JOIN difficulties d ON d.id = t.difficulty_id
            LEFT JOIN employees   e ON e.user_id = t.developer_id
            WHERE t.id = %s
        """, (task_id,))
        row = cur.fetchone()
        return dict(row) if row else None


def fetch_historical_estimates(board_id: int, difficulty_code: str | None, priority_name: str | None) -> dict:
    """
    Pull avg/median time_spent from completed tasks on the same board
    with matching difficulty and priority (progressively relaxing filters).
    """
    with db_cursor() as cur:
        # Exact match: same board + difficulty + priority
        cur.execute("""
            SELECT
                ROUND(AVG(t.time_spent))    AS avg_hours,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY t.time_spent) AS median_hours,
                COUNT(*)                    AS sample_count
            FROM tasks t
            JOIN statuses    s ON s.id = t.status_id
            LEFT JOIN difficulties d ON d.id = t.difficulty_id
            LEFT JOIN priorities   p ON p.id = t.priority_id
            WHERE t.board_id = %s
              AND s.code = 'done'
              AND t.time_spent > 0
              AND (%s IS NULL OR d.code = %s)
              AND (%s IS NULL OR p.name = %s)
        """, (board_id, difficulty_code, difficulty_code, priority_name, priority_name))
        exact = dict(cur.fetchone() or {})

        # Broad match: any done task on this board with time_spent
        cur.execute("""
            SELECT
                ROUND(AVG(t.time_spent))    AS avg_hours,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY t.time_spent) AS median_hours,
                COUNT(*)                    AS sample_count,
                MIN(t.time_spent)           AS min_hours,
                MAX(t.time_spent)           AS max_hours
            FROM tasks t
            JOIN statuses s ON s.id = t.status_id
            WHERE t.board_id = %s AND s.code = 'done' AND t.time_spent > 0
        """, (board_id,))
        broad = dict(cur.fetchone() or {})

        # Per-difficulty averages on this board
        cur.execute("""
            SELECT d.code AS difficulty_code, ROUND(AVG(t.time_spent)) AS avg_hours, COUNT(*) AS cnt
            FROM tasks t
            JOIN statuses    s ON s.id = t.status_id
            JOIN difficulties d ON d.id = t.difficulty_id
            WHERE t.board_id = %s AND s.code = 'done' AND t.time_spent > 0
            GROUP BY d.code
        """, (board_id,))
        by_difficulty = [dict(r) for r in cur.fetchall()]

        return {
            "exact_match": exact,
            "broad": broad,
            "by_difficulty": by_difficulty,
        }


def fetch_board_analytics(board_id: int) -> dict:
    """Aggregate board-level stats for analytics."""
    with db_cursor() as cur:
        cur.execute("""
            SELECT
                COUNT(*) AS total_tasks,
                SUM(CASE WHEN s.code = 'done' THEN 1 ELSE 0 END) AS done_tasks,
                SUM(CASE WHEN s.code = 'in_progress' THEN 1 ELSE 0 END) AS in_progress_tasks,
                SUM(CASE WHEN s.code = 'to_do' THEN 1 ELSE 0 END) AS todo_tasks,
                SUM(CASE WHEN d.code = 'hard' AND s.code = 'done' THEN 1 ELSE 0 END) AS hard_done,
                ROUND(AVG(t.time_spent) FILTER (WHERE s.code = 'done'), 1) AS avg_time_spent_done
            FROM tasks t
            JOIN statuses s ON s.id = t.status_id
            LEFT JOIN difficulties d ON d.id = t.difficulty_id
            WHERE t.board_id = %s
        """, (board_id,))
        stats = dict(cur.fetchone() or {})

        cur.execute("""
            SELECT
                t.developer_id AS user_id,
                COALESCE(e.full_name, 'Unknown') AS full_name,
                COUNT(*) AS total,
                SUM(CASE WHEN s.code = 'done' THEN 1 ELSE 0 END) AS done
            FROM tasks t
            JOIN statuses s ON s.id = t.status_id
            LEFT JOIN employees e ON e.user_id = t.developer_id
            WHERE t.board_id = %s AND t.developer_id IS NOT NULL
            GROUP BY t.developer_id, e.full_name
            ORDER BY done DESC
        """, (board_id,))
        stats["member_stats"] = [dict(r) for r in cur.fetchall()]

        cur.execute("""
            SELECT TO_CHAR(DATE_TRUNC('day', created_at), 'YYYY-MM-DD') AS day,
                   COUNT(*) AS tasks_created
            FROM tasks
            WHERE board_id = %s
            GROUP BY day
            ORDER BY day
        """, (board_id,))
        stats["daily_created"] = [dict(r) for r in cur.fetchall()]

        return stats
