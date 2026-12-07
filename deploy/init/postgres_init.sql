-- Argus Phase 1 PostgreSQL + TimescaleDB Initialization
CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS industries (
    industry_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    description TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('curated', 'llm_created')),
    parent_industry_id TEXT NULL REFERENCES industries(industry_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS sites (
    site_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    inferred_industry_id TEXT NOT NULL DEFAULT 'generic-fallback' REFERENCES industries(industry_id),
    industry_confidence REAL NOT NULL DEFAULT 0.0,
    industry_locked BOOLEAN NOT NULL DEFAULT FALSE,
    reid_opt_in BOOLEAN NOT NULL DEFAULT FALSE,
    timezone TEXT NOT NULL DEFAULT 'UTC',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS feeds (
    feed_id TEXT PRIMARY KEY,
    site_id TEXT NOT NULL REFERENCES sites(site_id),
    name TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN ('rtsp', 'webcam', 'file', 'web_stream')),
    source_uri TEXT NOT NULL,
    feed_type TEXT NOT NULL DEFAULT 'unknown',
    feed_type_confidence REAL NOT NULL DEFAULT 0.0,
    zones_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    target_fps REAL NOT NULL DEFAULT 5.0,
    status TEXT NOT NULL DEFAULT 'profiling',
    last_frame_at TIMESTAMPTZ NULL
);

CREATE TABLE IF NOT EXISTS site_profiling_audit (
    audit_id TEXT PRIMARY KEY,
    site_id TEXT NOT NULL,
    feed_id TEXT NULL,
    sampled_clip_uris JSONB NOT NULL DEFAULT '[]'::jsonb,
    vlm_model_id TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    proposed_industry_id TEXT NOT NULL,
    proposed_feed_type TEXT NOT NULL,
    confidence REAL NOT NULL,
    reasoning TEXT NOT NULL,
    vote_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    model_type TEXT NOT NULL,
    runtime TEXT NOT NULL,
    vram_mb INT NOT NULL DEFAULT 0,
    ram_mb INT NOT NULL DEFAULT 128,
    license_spdx TEXT NOT NULL,
    commercial_use_allowed BOOLEAN NOT NULL,
    version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT PRIMARY KEY,
    version TEXT NOT NULL,
    category_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    description TEXT NOT NULL,
    tier SMALLINT NOT NULL CHECK (tier IN (0, 1, 2)),
    priority SMALLINT NOT NULL DEFAULT 50,
    risk_level TEXT NOT NULL DEFAULT 'standard',
    guardrail_status TEXT NOT NULL DEFAULT 'approved',
    spec_json JSONB NOT NULL,
    provenance_sha256 TEXT NOT NULL,
    author TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT NOT NULL,
    site_id TEXT NOT NULL,
    feed_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    capability_skill_id TEXT NULL,
    event_type TEXT NOT NULL,
    claim_kind TEXT NOT NULL CHECK (claim_kind IN ('detection', 'prediction')),
    severity TEXT NOT NULL,
    timestamp_start TIMESTAMPTZ NOT NULL,
    timestamp_end TIMESTAMPTZ NOT NULL,
    confidence REAL NOT NULL,
    payload_json JSONB NOT NULL,
    PRIMARY KEY (event_id, timestamp_start)
);

SELECT create_hypertable('events', 'timestamp_start', if_not_exists => TRUE);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    site_id TEXT NOT NULL,
    feed_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    claim_kind TEXT NOT NULL,
    dedup_key TEXT NOT NULL,
    first_seen_at TIMESTAMPTZ NOT NULL,
    last_seen_at TIMESTAMPTZ NOT NULL,
    event_count INT NOT NULL DEFAULT 1,
    peak_confidence REAL NOT NULL,
    clip_uri TEXT NULL,
    status TEXT NOT NULL DEFAULT 'open'
);

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id TEXT PRIMARY KEY,
    actor_id TEXT NOT NULL,
    action TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    details_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
