source ~/Software/geant4-11.4.3/bin/geant4.sh; source ~/Software/root_6_40/bin/thisroot.sh
cd /media/ucla/work/ntof_pass2/pair5/team/physics/g4; root -l -b -q -e 'for (auto n : {"hard_11_t0.root","hard_12_t0.root"}) { TFile *f = TFile::Open(n); f->ls(); for (auto k : {"EventTree","HitTree"}) { TTree *t=(TTree*)f->Get(k); if (t) printf("%s %s %lld\n",n,k,t->GetEntries()); } }'
