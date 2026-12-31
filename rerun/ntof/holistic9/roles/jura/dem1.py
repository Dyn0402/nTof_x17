# merge the four Copernicus tiles, cut +-55 km around building 380, float32 npz
import rasterio,numpy as np
from rasterio.merge import merge
from rasterio.windows import from_bounds
LAT,LON=46.234943,6.045047
r=[rasterio.open(f'dem/cop_{t}.tif') for t in('N46_00_E006','N46_00_E005','N45_00_E006','N45_00_E005')]
b=(LON-.72,LAT-.5,LON+.72,LAT+.5)
a,T=merge(r,bounds=b); a=a[0].astype('f4'); print(a.shape,T,a.min(),a.max())
lon=T.c+T.a*(np.arange(a.shape[1])+.5); lat=T.f+T.e*(np.arange(a.shape[0])+.5)
np.savez('dem/cop.npz',z=a,lon=lon,lat=lat); 
i=np.argmin(abs(lat-LAT));j=np.argmin(abs(lon-LON)); print('site DSM',a[i-1:i+2,j-1:j+2])
from pyproj import Transformer
print('LV95',Transformer.from_crs(4326,2056,always_xy=True).transform(LON,LAT))
