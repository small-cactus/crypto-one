#!/usr/bin/env bash
docker compose -f docker/docker-compose.yml exec trainer python models/train.py 