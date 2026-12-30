for i in $(seq 1 110); do [ -s pose_turned.csv ] && [ -s pose_id.csv ] && [ -s pose_t180.csv ] && break; sleep 5; done; cat pose_*.log g4pts1.log
