"""Run in a scratch directory containing egypt.osm.pbf from Geofabrik.
Uses osmium, numpy, shapely and pyproj. The derivative database is ODbL 1.0.
"""
from pathlib import Path
import collections,gzip,json,math,struct,sys,urllib.request
import osmium as osm
import shapely as sh
from pyproj import Transformer

url='https://router.project-osrm.org/route/v1/driving/31.2357,30.0444;29.8990,31.2024;29.8851,31.2126?overview=full&geometries=geojson&steps=true'
if not Path('trip.json').exists():urllib.request.urlretrieve(url,'trip.json')
route=json.load(open('trip.json'))['routes'][0]
coords=route['geometry']['coordinates']
utm=Transformer.from_crs(4326,32636,always_xy=True)
east,north=utm.transform(*coords[0])
def project(lon,lat):
 x,y=utm.transform(lon,lat)
 return round(x-east,2),round(north-y,2)
points=[project(*p) for p in coords]
path=sh.LineString(points)
# Keep the metropolitan areas and a corridor to either side of the highway.
def rect(w,s,e,n):
 return sh.box(*project(w,n),*project(e,s))
coverage=sh.union_all([rect(30.82,29.76,31.82,30.28),rect(29.48,30.86,30.20,31.36),path.buffer(2700)])
sh.prepare(coverage)
steps=[]
for leg in route['legs']:
 for s in leg['steps']:
  if not s['distance']:continue
  p=project(*s['maneuver']['location'])
  steps.append([points.index(p),s['name'],s['maneuver'].get('modifier','')])
meta=dict(points=points,steps=steps,length=route['distance'],origin=[east,north])
tiles=collections.defaultdict(bytearray)
stats=collections.Counter()
size=256
def write(kind,val,pts):
 if len(pts)<2:return
 x,z=pts[len(pts)//2]
 i,j=math.floor(x/size),math.floor(z/size)
 xy=[round((a-b)*4) for p in pts for a,b in zip(p,(i*size,j*size))]
 tiles[i,j]+=struct.pack('<BBH'+'h'*len(xy),kind,val,len(pts),*xy)
 stats[kind]+=1

def stroke(kind,width,pts):
 chunk=[]
 for p in pts:
  if chunk:
   a,b=chunk[-1]
   n=math.ceil(math.hypot(p[0]-a,p[1]-b)/160)
   for k in range(1,n):
    q=(a+(p[0]-a)*k/n,b+(p[1]-b)*k/n)
    chunk.append(q);write(kind,width,chunk);chunk=[q]
   if math.dist(chunk[0],p)>140:
    write(kind,width,chunk);chunk=chunk[-1:]
  chunk.append(p)
 write(kind,width,chunk)

def area(kind,poly):
 if poly.is_empty:return
 if not isinstance(poly,sh.Polygon):
  if hasattr(poly,'geoms'):
   for p in poly.geoms:area(kind,p)
  return
 if poly.area<5:return
 x,z,u,v=poly.bounds
 if max(u-x,v-z)>285 or len(poly.interiors):
  if not poly.is_valid:poly=sh.make_valid(poly)
  if u-x>v-z:boxes=[(x,z,(x+u)/2,v),((x+u)/2,z,u,v)]
  else:boxes=[(x,z,u,(z+v)/2),(x,(z+v)/2,u,v)]
  for b in boxes:
   box=sh.box(*b)
   if sh.intersects(coverage,box):area(kind,sh.intersection(box,poly))
 else:write(kind,0,list(poly.exterior.coords)[:-1])

roads={'motorway':14,'trunk':12,'primary':11,'secondary':9,'tertiary':8,'unclassified':7,'residential':6,'living_street':5,'service':4,'road':6,'track':4,'busway':6}
def compact(nodes):
 return [project(n.lon,n.lat) for n in nodes if n.location.valid()]
def height(t):
 try:return min(245,max(3,round(float(t.get('height','').split(' ')[0]) if 'height' in t else float(t['building:levels'])*3.1)))
 except (ValueError,KeyError):return 0
shore=[]
fp=osm.FileProcessor('egypt.osm.pbf').with_locations().with_areas(osm.filter.KeyFilter('natural','water','waterway'))
fp=fp.with_filter(osm.filter.EntityFilter(osm.osm.WAY|osm.osm.AREA)).with_filter(osm.filter.KeyFilter('highway','building','natural','landuse','leisure','waterway'))
for f in fp:
 t=f.tags
 if f.is_area():
  if t.get('natural')!='water' and t.get('waterway')!='riverbank':continue
  for ring in f.outer_rings():
   poly=sh.Polygon(compact(ring),[compact(r) for r in f.inner_rings(ring)])
   if sh.intersects(coverage,poly):area(3,poly.simplify(2))
  continue
 if len(f.nodes)<2 or not f.nodes[0].location.valid():continue
 p=f.nodes[0]
 if t.get('natural')=='coastline':
  if 28.9<p.lon<30.8 and p.lat>30.6:shore.append(sh.LineString(compact(f.nodes)))
  continue
 if not (29.4<p.lon<31.9 and 29.7<p.lat<31.4):continue
 x,z=project(p.lon,p.lat)
 if not sh.contains_xy(coverage,x,z):continue
 h=t.get('highway','')
 if h in roads or h.endswith('_link'):
  width=roads.get(h,6)
  try:width=max(4,min(26,int(t['lanes'])*3.35+.6))
  except (ValueError,KeyError):pass
  pts=compact(f.nodes)
  if len(pts)>2:pts=list(sh.LineString(pts).simplify(.38).coords)
  stroke(1,round(width*4),pts)
  stats['roads']+=1
 elif 'building' in t and f.is_closed() and t['building'] not in ('no','roof','ruins','construction'):
  pts=compact(f.nodes)[:-1]
  if len(pts)<3:continue
  if len(pts)>6:pts=list(sh.Polygon(pts).simplify(.5).exterior.coords)[:-1]
  if len(pts)>=3:write(2,height(t),pts)
 elif (t.get('landuse') in ('grass','forest','orchard','meadow','farmland') or t.get('leisure') in ('park','garden','golf_course')) and f.is_closed() and len(f.nodes)>3:
  area(4,sh.Polygon(compact(f.nodes)).simplify(2))
# Close the Mediterranean shoreline against a rectangle north of Alexandria.
coast=rect(29.44,30.81,30.23,31.39)
parts=sh.get_parts(sh.intersection(sh.multilinestrings(shore),coast))
polys=sh.get_parts(sh.polygonize(sh.get_parts(sh.union_all([coast.boundary,*parts]))))
sea=next(g for g in polys if g.contains(sh.Point(project(29.9,31.32))))
print('sea',sea.area,sea.bounds,len(polys),flush=True)
assert not sea.contains(sh.Point(project(29.91,31.16)))
area(3,sea.simplify(.7))
meta['stats']=dict(stats)
with gzip.open('egypt.bin','wb',compresslevel=6) as out:
 data=json.dumps(meta,ensure_ascii=False,separators=(',',':')).encode()
 data+=b' '*(-len(data)%4)
 out.write(struct.pack('<I',len(data)));out.write(data)
 for (i,j),block in sorted(tiles.items()):
  out.write(struct.pack('<hhI',i,j,len(block)));out.write(block)
print(stats,len(tiles),path.length)
