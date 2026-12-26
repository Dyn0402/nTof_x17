"""rate_check.py -- numbers behind the sentence 'far tracks are N times above the cosmics' and the cosmic share in time slices"""
import pandas as pd
p=pd.read_csv('props.csv'); print(p[p.own][['arm','ms','n','f60','c60']].to_string()); print('far/cosmics:',(1/p[p.own].c60).round(1).tolist())
