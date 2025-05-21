#!/bin/bash
echo "Currently running distributed crawler system:"
echo "---------------------------------------------"
echo -n "Coordinator: "
ps aux | grep "[c]rawl_coordinator.py" | wc -l
echo -n "Crawlers: "
ps aux | grep "[c]rawl_worker.py" | wc -l
echo "---------------------------------------------"
echo "Coordinator process:"
ps aux | grep "[c]rawl_coordinator.py"
echo "---------------------------------------------"
echo "Crawler processes:"
ps aux | grep "[c]rawl_worker.py"
