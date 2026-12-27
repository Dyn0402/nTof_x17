cd /tmp/dneff_protons; S=root://eosctapublicdisk.cern.ch/
pick(){ awk -v lo=$2 -v hi=$3 '$1>lo && $1<hi {print $3}' tape_$1.txt | sort | awk -v n=$4 '{a[NR]=$1} END{s=NR/n; if(s<1)s=1; for(i=s/2;i<=NR;i+=s) print a[int(i)+1]}' ; }
( pick 2021 3e7 1.6e8 26; pick 2022 4e7 1.2e8 8; pick 2023 4e7 1.2e8 8; pick 2024 4e7 1.2e8 8 ) | grep root > sel.txt
wc -l sel.txt; for y in 2021 2022 2023 2024; do awk -v y=$y 'NR==FNR{k[$1];next} ($3 in k){s+=$1;n++} END{print y,n,s/1e6" MB"}' sel.txt tape_$y.txt; done
xrdfs $S prepare -s $(cat sel.txt) 2>&1 | tail -2
