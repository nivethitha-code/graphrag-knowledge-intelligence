-- Runs once, the first time the database volume is created.
-- The main `graphrag` database is created by the POSTGRES_DB setting; its tables are
-- created by the backend on startup (backend/app/db.py). This adds a separate
-- database for the automated tests so they never touch your real data.
CREATE DATABASE graphrag_test;
\connect graphrag_test
CREATE EXTENSION IF NOT EXISTS vector;
\connect graphrag
CREATE EXTENSION IF NOT EXISTS vector;
