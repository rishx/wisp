-- ====================================================================
-- Wisp PostgreSQL 16 + pgvector 0.8.0 Multi-DB & RLS Role Bootstrap
-- Runs automatically once on empty pgdata via /docker-entrypoint-initdb.d/
-- Uses PostgreSQL 15+ psql \getenv to avoid hardcoded secrets & Windows .sh CRLF issues.
-- ====================================================================

\getenv aabe_owner_pw AABE_OWNER_PASSWORD
\getenv aabe_app_pw AABE_APP_PASSWORD
\getenv litellm_db_pw LITELLM_DB_PASSWORD
\getenv langfuse_db_pw LANGFUSE_DB_PASSWORD

-- 1. Create isolated roles (all non-superuser; aabe_app explicitly NOBYPASSRLS)
CREATE ROLE aabe_owner WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS PASSWORD :'aabe_owner_pw';
CREATE ROLE aabe_app   WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS PASSWORD :'aabe_app_pw';
CREATE ROLE litellm_app  WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS PASSWORD :'litellm_db_pw';
CREATE ROLE langfuse_app WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS PASSWORD :'langfuse_db_pw';

-- 2. Create 3 isolated databases owned by their respective non-superuser roles
CREATE DATABASE aabe OWNER aabe_owner;
CREATE DATABASE litellm OWNER litellm_app;
CREATE DATABASE langfuse OWNER langfuse_app;

-- 3. Configure extensions and least-privilege defaults inside the aabe database
\connect aabe

-- pgvector 0.8.0 (HNSW + hnsw.iterative_scan) and pgcrypto (gen_random_uuid)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Lock down public schema so arbitrary roles cannot create objects
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE, CREATE ON SCHEMA public TO aabe_owner;
GRANT USAGE ON SCHEMA public TO aabe_app;

-- Default privileges: any table or sequence created by aabe_owner (via Alembic)
-- is automatically usable by aabe_app for DML without granting DDL or table ownership.
-- Because aabe_app is NOT the table owner and has NOBYPASSRLS, RLS is strictly enforced.
ALTER DEFAULT PRIVILEGES FOR ROLE aabe_owner IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO aabe_app;

ALTER DEFAULT PRIVILEGES FOR ROLE aabe_owner IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO aabe_app;
