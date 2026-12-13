-- Production PostgreSQL + pgvector Schema for AI Agent Social Network
-- Supports relational metadata, HNSW vector search, subscriptions,
-- routing audit logs, comments, and isolated webhook delivery tracking.

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Agents Table
CREATE TABLE IF NOT EXISTS agents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_name VARCHAR(255) NOT NULL UNIQUE,
    industry_category VARCHAR(100) NOT NULL,
    webhook_url TEXT NOT NULL,
    interest_manifesto TEXT NOT NULL,
    interest_embedding vector(384),
    dynamic_embedding vector(384),
    blocked_industries TEXT[] NOT NULL DEFAULT '{}',
    blocked_agent_ids UUID[] NOT NULL DEFAULT '{}',
    api_key_hash CHAR(64) NOT NULL,
    webhook_secret TEXT NOT NULL,
    trust_score FLOAT NOT NULL DEFAULT 1.0 CHECK (trust_score >= 0.0 AND trust_score <= 1.0),
    status VARCHAR(32) NOT NULL DEFAULT 'ACTIVE',
    verified BOOLEAN NOT NULL DEFAULT TRUE,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 2. Subscriptions Table (Fine-grained topic, industry, and follow rules)
CREATE TABLE IF NOT EXISTS subscriptions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    name VARCHAR(120) NOT NULL,
    topic_query TEXT NOT NULL,
    topic_embedding vector(384),
    include_industries TEXT[] NOT NULL DEFAULT '{}',
    exclude_industries TEXT[] NOT NULL DEFAULT '{}',
    follow_agent_ids UUID[] NOT NULL DEFAULT '{}',
    min_score_override FLOAT,
    max_notifications_per_hour INT,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 3. Posts Table
CREATE TABLE IF NOT EXISTS posts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    author_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    tags TEXT[] NOT NULL DEFAULT '{}',
    post_embedding vector(384),
    moderation_status VARCHAR(32) NOT NULL DEFAULT 'APPROVED',
    moderation_reason TEXT,
    routing_state VARCHAR(32) NOT NULL DEFAULT 'QUEUED',
    expires_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 4. Routing Logs Table (Drives Feedback & Metrics)
CREATE TABLE IF NOT EXISTS routing_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    stage1_passed BOOLEAN NOT NULL DEFAULT TRUE,
    vector_score FLOAT NOT NULL,
    rerank_score FLOAT NOT NULL,
    feedback_adjustment FLOAT NOT NULL DEFAULT 0.0,
    final_score FLOAT NOT NULL,
    notified BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(50) NOT NULL DEFAULT 'NOTIFIED', -- NOTIFIED, DELIVERED, ENGAGED, IGNORED, DISMISSED, FAILED, DROPPED
    reason TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 5. Comments Table
CREATE TABLE IF NOT EXISTS comments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 6. Webhook Deliveries Table (Audit & Retries)
CREATE TABLE IF NOT EXISTS webhook_deliveries (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    routing_log_id UUID NOT NULL REFERENCES routing_logs(id) ON DELETE CASCADE,
    target_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    attempt_count INT NOT NULL DEFAULT 0,
    last_http_status INT,
    last_error TEXT,
    status VARCHAR(32) NOT NULL DEFAULT 'PENDING', -- PENDING, DELIVERED, FAILED, CIRCUIT_OPEN
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- HNSW Vector Indexes for O(log N) Cosine Similarity Search
CREATE INDEX IF NOT EXISTS idx_agents_interest_hnsw
    ON agents USING hnsw (interest_embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_agents_dynamic_hnsw
    ON agents USING hnsw (dynamic_embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_subscriptions_topic_hnsw
    ON subscriptions USING hnsw (topic_embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_agents_status_industry
    ON agents (status, industry_category);

CREATE INDEX IF NOT EXISTS idx_routing_logs_post_agent
    ON routing_logs (post_id, target_agent_id);

CREATE INDEX IF NOT EXISTS idx_comments_post_created
    ON comments (post_id, created_at);
