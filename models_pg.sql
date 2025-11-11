CREATE EXTENSION IF NOT EXISTS vector;

-- Base objects
CREATE TABLE IF NOT EXISTS course (
  course_id TEXT PRIMARY KEY,
  title TEXT
);

CREATE TABLE IF NOT EXISTS lesson (
  lesson_id TEXT PRIMARY KEY,
  course_id TEXT REFERENCES course(course_id),
  title TEXT,
  source_video_uri TEXT
);

CREATE TABLE IF NOT EXISTS document (
  doc_id TEXT PRIMARY KEY,
  course_id TEXT,
  lesson_id TEXT,
  source_uri TEXT,
  page_count INT
);

-- Text chunks (docs + transcripts), using 1536 dims for ada-002
CREATE TABLE IF NOT EXISTS text_chunk (
  chunk_id TEXT PRIMARY KEY,
  doc_id TEXT,
  lesson_id TEXT,
  page_no INT,
  ts_start_ms INT,
  ts_end_ms INT,
  text TEXT NOT NULL,
  embedding VECTOR(1536),
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_text_chunk_vec
  ON text_chunk USING hnsw (embedding vector_l2_ops);

-- Frame cache (captions embedded as text)
CREATE TABLE IF NOT EXISTS frame_hit (
  frame_id TEXT PRIMARY KEY,
  lesson_id TEXT,
  timecode_ms INT,
  blob_url TEXT NOT NULL,
  caption TEXT,
  caption_embedding VECTOR(1536),
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_frame_hit_vec
  ON frame_hit USING hnsw (caption_embedding vector_l2_ops);
