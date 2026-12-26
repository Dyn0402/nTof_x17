while :; do sleep 240; n=$(ssh -o BatchMode=yes lxplus 'condor_q 4894165 -af JobStatus | wc -l' 2>/dev/null); echo "$(date +%T) $n"; [ "$n" = 0 ] && break; done
