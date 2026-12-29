"""12B share of own triggers / tracked own triggers against time: late exponential + constant, live time from captrk/den.csv and eff_early.csv"""
import pandas as pd,numpy as np
D=pd.read_csv('../captrk/den.csv'); print(D.columns.tolist(),sorted(D.lo.unique())); L=pd.read_csv('../captrk/eff_early.csv'); print(D[(D.arm=='A')].groupby('cls')[['pulses','protons']].first())
