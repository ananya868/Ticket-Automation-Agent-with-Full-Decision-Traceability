-- Runs once, on a fresh postgres_data volume.
--
-- The compose Postgres backs two separate concerns:
--   langfuse      created by POSTGRES_DB, owned by the Langfuse stack
--   traceability  created here, owned by this project's decision-audit layer
--
-- They are kept in separate databases on purpose. The traceability layer is
-- compliance-grade evidence and must not share a schema with, or be migrated
-- by, a third-party tool.
CREATE DATABASE traceability;
