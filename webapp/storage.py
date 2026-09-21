"""Persistent pilot storage. Each operation opens a short-lived SQLite connection.

Tokens are encrypted; other records are scoped to an opaque account ID. Never
export tokens or treat saved recommendations as confirmed listening events.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import sqlite3
import time

from cryptography.fernet import Fernet


class Store:
    def __init__(self, path, encryption_key):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.cipher = Fernet(encryption_key)
        with self.connect() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY, spotify_id TEXT UNIQUE, name TEXT NOT NULL DEFAULT '',
                    created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS tokens (
                    user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
                    provider TEXT NOT NULL, encrypted BLOB NOT NULL,
                    PRIMARY KEY(user_id, provider));
                CREATE TABLE IF NOT EXISTS plans (
                    id TEXT PRIMARY KEY, user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
                    created REAL NOT NULL, request_key TEXT NOT NULL,
                    demo INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'building',
                    payload TEXT NOT NULL DEFAULT '{}', playlist_id TEXT, error TEXT,
                    UNIQUE(user_id, request_key));
                CREATE INDEX IF NOT EXISTS plans_user ON plans(user_id, created);
                CREATE TABLE IF NOT EXISTS activities (
                    user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
                    id TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(user_id, id));
                CREATE TABLE IF NOT EXISTS feedback (
                    plan_id TEXT PRIMARY KEY REFERENCES plans(id) ON DELETE CASCADE,
                    user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
                    updated REAL NOT NULL, completed_on TEXT NOT NULL,
                    duration_min REAL NOT NULL, distance_miles REAL NOT NULL,
                    enjoyment INTEGER NOT NULL, music_fit INTEGER NOT NULL,
                    notes TEXT NOT NULL, activity_id TEXT,
                    UNIQUE(user_id, activity_id));
                PRAGMA user_version=1;
            ''')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def user(self, uid):
        with self.connect() as db:
            row = db.execute('SELECT * FROM users WHERE id=?', (uid,)).fetchone()
            return dict(row) if row else None

    def create_user(self):
        uid = secrets.token_urlsafe(24)
        with self.connect() as db:
            db.execute('INSERT INTO users(id, created) VALUES (?, ?)', (uid, time.time()))
        return uid

    def spotify_user(self, spotify_id, name):
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO users VALUES (?, ?, ?, ?)',
                       (secrets.token_urlsafe(24), spotify_id, name, time.time()))
            db.execute('UPDATE users SET name=? WHERE spotify_id=?', (name, spotify_id))
            return db.execute('SELECT id FROM users WHERE spotify_id=?', (spotify_id,)).fetchone()['id']

    def token(self, uid, provider):
        with self.connect() as db:
            row = db.execute('SELECT encrypted FROM tokens WHERE user_id=? AND provider=?',
                             (uid, provider)).fetchone()
        return json.loads(self.cipher.decrypt(row['encrypted'])) if row else None

    def save_token(self, uid, provider, token):
        encrypted = self.cipher.encrypt(json.dumps(token).encode())
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO tokens VALUES (?, ?, ?)', (uid, provider, encrypted))

    def disconnect(self, uid, provider):
        with self.connect() as db:
            db.execute('DELETE FROM tokens WHERE user_id=? AND provider=?', (uid, provider))
            if provider == 'strava':
                db.execute('DELETE FROM activities WHERE user_id=?', (uid,))

    def new_plan(self, uid, request_key, demo):
        pid = secrets.token_urlsafe(16)
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO plans(id,user_id,created,request_key,demo) VALUES (?,?,?,?,?)',
                       (pid, uid, time.time(), request_key, int(demo)))
            row = db.execute('SELECT id FROM plans WHERE user_id=? AND request_key=?',
                             (uid, request_key)).fetchone()
            return row['id'], row['id'] == pid

    def update_plan(self, uid, pid, **values):
        if not values or not set(values) <= {'status', 'payload', 'playlist_id', 'error'}:
            raise ValueError('Unsupported plan update')
        if 'payload' in values:
            values['payload'] = json.dumps(values['payload'], allow_nan=False)
        with self.connect() as db:
            db.execute('UPDATE plans SET ' + ','.join(f'{k}=?' for k in values) + ' WHERE id=? AND user_id=?',
                       (*values.values(), pid, uid))

    def claim_publish(self, uid, pid):
        with self.connect() as db:
            return db.execute("UPDATE plans SET status='publishing',error=NULL WHERE id=? AND user_id=? "
                              "AND demo=0 AND status IN ('preview','publish_failed')",
                              (pid, uid)).rowcount == 1

    @staticmethod
    def decode_plan(row):
        if not row:
            return None
        result = dict(row)
        result['payload'] = json.loads(result['payload'])
        return result

    def plan(self, uid, pid):
        with self.connect() as db:
            return self.decode_plan(db.execute('SELECT * FROM plans WHERE id=? AND user_id=?', (pid, uid)).fetchone())

    def history(self, uid):
        with self.connect() as db:
            rows = db.execute('SELECT p.*, f.enjoyment, f.music_fit, f.completed_on, f.duration_min, '
                              'f.distance_miles FROM plans p LEFT JOIN feedback f ON f.plan_id=p.id '
                              'WHERE p.user_id=? ORDER BY p.created DESC', (uid,)).fetchall()
            return [self.decode_plan(row) for row in rows]

    def feedback(self, uid, pid):
        with self.connect() as db:
            row = db.execute('SELECT * FROM feedback WHERE plan_id=? AND user_id=?', (pid, uid)).fetchone()
            return dict(row) if row else None

    def save_feedback(self, uid, pid, values):
        if not self.plan(uid, pid):
            raise ValueError('Plan not found')
        fields = ('completed_on', 'duration_min', 'distance_miles', 'enjoyment', 'music_fit', 'notes', 'activity_id')
        with self.connect() as db:
            db.execute('INSERT INTO feedback VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(plan_id) DO UPDATE SET '
                       'updated=excluded.updated,' + ','.join(f'{f}=excluded.{f}' for f in fields),
                       (pid, uid, time.time(), *(values[f] for f in fields)))

    def save_activities(self, uid, activities):
        with self.connect() as db:
            for activity in activities:
                db.execute('INSERT OR REPLACE INTO activities VALUES (?,?,?)',
                           (uid, str(activity['id']), json.dumps(activity, allow_nan=False)))

    def activities(self, uid):
        with self.connect() as db:
            rows = db.execute('SELECT payload FROM activities WHERE user_id=?', (uid,)).fetchall()
            return sorted([json.loads(r['payload']) for r in rows], key=lambda a: a['start_date'], reverse=True)

    def delete_user(self, uid):
        with self.connect() as db:
            db.execute('DELETE FROM users WHERE id=?', (uid,))
