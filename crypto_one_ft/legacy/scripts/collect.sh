#!/usr/bin/env bash
docker compose -f docker/docker-compose.yml exec collector python collectors/helius_stream_collector.py 