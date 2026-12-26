#!/bin/bash
# jobs.sh -- all samples, one after the other, 5 threads (about 1 h)
cd $(dirname $0); export WORK_DATA=${WORK_DATA:-/media/ucla/work}
for s in 1 2; do bash run.sh main_s$s 500000 $s 20; done
XR_FLIP=1 bash run.sh flip_s1 500000 11 20
XR_NOPAI=1 bash run.sh nopai 200000 21 0
XR_G4PIXE=1 bash run.sh g4pixe_s1 500000 31 0
echo ALLDONE
