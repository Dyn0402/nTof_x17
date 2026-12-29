until [ $(grep -c "TIME.*pipe" logs/q1.out) -ge 2 ]; do sleep 10; done
./g4.sh base_none 1000000 6301 .003 .6 none room_0709_np.txt & ./g4.sh base_b4c 1000000 6302 .003 .6 b4c r3_b4n.txt & wait
