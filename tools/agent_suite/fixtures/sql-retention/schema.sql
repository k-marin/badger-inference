CREATE TABLE accounts(id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, is_test INTEGER NOT NULL);
CREATE TABLE events(id INTEGER PRIMARY KEY, account_id INTEGER NOT NULL, occurred_at TEXT NOT NULL, kind TEXT NOT NULL);
CREATE INDEX events_account_time ON events(account_id, occurred_at);
