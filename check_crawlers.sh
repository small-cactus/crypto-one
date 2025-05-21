#!/bin/bash
echo "Currently running crawler instances:"
ps aux | grep "[c]rawl_worker.py" | wc -l
echo "-------------------------------------"
ps aux | grep "[c]rawl_worker.py"
