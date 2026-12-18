# Cairo to Alexandria

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), distributed under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The derivative database is available under ODbL in [public/egypt.bin](public/egypt.bin). Geometry is sourced from the [Geofabrik Egypt extract](https://download.geofabrik.de/africa/egypt.html). The driving itinerary was calculated with [OSRM](https://project-osrm.org/) using a waypoint on the Corniche.

The atlas includes roads within the Cairo and Alexandria metro windows plus a buffer along the desert road. The approximate windows are 30.82–31.82° E by 29.76–30.28° N and 29.48–30.20° E by 30.86–31.36° N. The corridor buffer extends 2.7 km from the route. These bounds include adjacent towns. They are independent of administrative boundaries. Missing OSM features, non-motor roads, parts of multipolygons and boundary-crossing features can be absent. Distances on the route use OSRM's 223,594.4 m total and proportionally scaled UTM chainage. No route distance compression is applied for gameplay.

## Rebuilding

Run scripts/egypt.py in a scratch directory with egypt.osm.pbf from Geofabrik. Python dependencies include osmium, shapely and pyproj. The script downloads one route response unless trip.json is already present. Copy the resulting egypt.bin to public/. A new extract or routing update can change the result. The shipped file uses the 261216 extract.

The gzip stream starts with a little-endian uint32 JSON byte count followed by padded UTF-8 metadata containing the OSRM polyline, steps and UTM origin. Tile records contain signed int16 X and Z indices, uint32 data size and a sequence of features. A feature contains uint8 type, uint8 attribute, uint16 point count, then signed int16 pairs in quarter metres relative to the 256 m tile origin. Coordinates are UTM 36N relative to Tahrir, with Z increasing southward. Types 1 to 4 are roads, buildings, water and vegetation. Road width is in quarter metres. Building height is in metres or 0 for unknown. Sizes, lane markings and height defaults are illustrative. Roof shapes, façades, lamps, boats, shoreline props and landmarks are stylised. Bridges and tunnels share the road plane. This map is for gameplay only.

## Scenery

The game uses original AI-generated artwork for the façade atlas, distant skyline and tree cutouts. Buildings are extruded from available footprints. Shop fronts, parked cars, planting, guardrails, lighting, dunes and harbour details are illustrative. Parked cars are static collision objects. The trees and railings are scenery. A camera-facing tree and distant skyline can look flat from some viewpoints. Sea reflections use the sky panorama and animated wave normals.

The photographic materials [Sandy Gravel](https://polyhaven.com/a/sandy_gravel), [Concrete Pavement 02](https://polyhaven.com/a/concrete_pavement_02), [Grass Ground](https://polyhaven.com/a/grass_ground), [Large Sandstone Blocks](https://polyhaven.com/a/large_sandstone_blocks), [Coast Land Rocks 01](https://polyhaven.com/a/coast_land_rocks_01), [Asphalt 02](https://polyhaven.com/a/asphalt_02) and [Kloppenheim 06 Pure Sky](https://polyhaven.com/a/kloppenheim_06_puresky) are available from Poly Haven under [CC0](https://polyhaven.com/license).

## Falcon X1

The route planner uses the same game atlas and snaps a selected point to a road centreline within 180 metres. Presets use the game's starting locations. The aircraft follows a direct simulated flight, with vertical departure and arrival at the two ends. Roads, buildings and water use a simplified level of detail during the cruise. Fields outside atlas coverage are procedural. This is fictional gameplay and does not provide aviation or street navigation.

Placement of lamps and trees uses an exclusion zone around nearby road segments as well as the full width of the driving ribbon. It includes neighbouring tiles and the road surface overlap at junctions.
