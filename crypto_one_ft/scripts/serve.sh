#!/usr/bin/env bash
docker compose -f docker/docker-compose.yml exec api python models/inference_server.py 