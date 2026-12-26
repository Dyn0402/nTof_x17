"""floor.py -- lower limit of the decays: every electron that crosses a wall group above its edge and reaches a plastic bar counts, whatever its energy there."""
import io,contextlib,sys; sys.argv=['arms2.py','right','tables_new']
with contextlib.redirect_stdout(io.StringIO()): exec(open('arms2.py').read().split("for arm in ARM:")[0])
t=0
for arm in ARM: s=a[a[:,1]==G4[arm]]; we=np.array([S.edge(f'W{arm}{g}') for g in(1,2,3,4)])/np.array([S.W.k[f'{arm}{g}'] for g in(1,2,3,4)]); k=(s[:,[3,10]].max(1)>.05)&((s[:,[17,20,23,26]]/we).max(1)>1); t+=k.sum()/n; print(arm,round(k.sum()/n*1e3,1))
print('floor, all places',101.4/t,'capsule',101.4*.846/t)
