#!/bin/bash
# stopA.sh -- ends s9dig A after 37 batches (7,400 electrons); one false track then weighs < 5 per 1e5
for i in $(seq 1000); do [ $(ls /media/ucla/work/ntof_pass2/holistic3/second/s9/dig_A_* | wc -l) -ge 37 ] && break; sleep 5; done; pkill -f "s9dig.py A"
