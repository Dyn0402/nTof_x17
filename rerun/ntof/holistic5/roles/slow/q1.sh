while pgrep -f "o ./(m478_1[123]|late_)" >/dev/null || pgrep -f "sleep 420" >/dev/null || [ ! -s logs/late.out ]; do sleep 10; done
(ROOM_BORON=.0005 ./g4.sh hallB 1000000 6101 .003 .6 3he room_0801_np.txt)& (./g4.sh hallH 1000000 6102 .003 .6 3he room_0801_np.txt --room-hyd .02)& ./g4.sh hall0 1000000 6103 .003 .6 3he room_0801_np.txt & wait
X=../../holistic5/slow
SCAT=1 ./g4.sh pipe_none 1000000 6201 .003 .6 none $PWD/model/pipe_room_0709_np.txt & SCAT=1 ./g4.sh pipe_b4c 1000000 6202 .003 .6 b4c $PWD/model/pipe_r3_b4n.txt & SCAT=1 ./g4.sh pipe_3he 1000000 6203 .003 .6 3he $PWD/model/pipe_room_0801_np.txt & wait
