-- Webmail schema for Cloudflare D1
-- Apply with: npx wrangler d1 execute webmail --remote --file=./schema.sql

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS messages (
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  message_id   TEXT UNIQUE,                 -- RFC822 Message-ID, used for dedupe
  thread_id    TEXT NOT NULL,
  from_addr    TEXT NOT NULL,
  from_name    TEXT,
  to_addr      TEXT,
  subject      TEXT,
  snippet      TEXT,
  text_body    TEXT,
  html_body    TEXT,
  size         INTEGER,
  received_at  INTEGER NOT NULL,            -- unix ms
  is_read      INTEGER NOT NULL DEFAULT 0,
  is_starred   INTEGER NOT NULL DEFAULT 0,
  is_deleted   INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_messages_received ON messages(received_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_thread   ON messages(thread_id);
CREATE INDEX IF NOT EXISTS idx_messages_folder   ON messages(is_deleted, received_at DESC);

CREATE TABLE IF NOT EXISTS attachments (
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  message_id   INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  filename     TEXT,
  content_type TEXT,
  size         INTEGER,
  r2_key       TEXT                          -- set once blobs are stored in R2
);

CREATE INDEX IF NOT EXISTS idx_attachments_message ON attachments(message_id);
