#!/bin/bash
bash ana.sh ptfetch.py C 60 > log/ptfetchC.log 2>&1; bash ana.sh ptinj.py C run_116 5 C > log/pt_CC.log 2>&1
