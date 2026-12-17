// Street spacing, curb geometry and bounds shared by rendering, collision and HUD.
export const GRID=104, HALF_ROAD=14, LIMIT=3*GRID+HALF_ROAD
export const maps=[
 {id:'city',title:'NOVA CITY',label:'شوارع المدينة',radius:LIMIT,z:44},
 {id:'coast',title:'COSTA VERA',label:'ساحل فيرا',z:0},
 {id:'yard',title:'DRIFT PARK',label:'ساحة التدريب',radius:184,z:69},
 {id:'highway',title:'SUNRISE HIGHWAY',label:'الطريق السريع',z:0},
 {id:'egypt',title:'CAIRO  /  ALEXANDRIA',label:'القاهرة والإسكندرية',z:0}
]
export const pads=[[-50,-18],[50,-18],[0,88]]
export const blocks=[]
for(let i=-3;i<3;i++)for(let j=-3;j<3;j++)blocks.push([(i+.5)*GRID,(j+.5)*GRID])
export const junction=x=>Math.round(x/GRID)*GRID

export function respawn(c){
 if(c.map==='highway')return {x:0,z:c.z,yaw:0}
 if(c.map==='yard')return {x:0,z:69,yaw:0}
 const x=junction(c.x),z=junction(c.z)
 const vertical=Math.abs(c.x-x)<Math.abs(c.z-z)
 const interior=a=>Math.max(-3*GRID,Math.min(3*GRID,a))
 const inward=a=>Math.abs(a)>2.7*GRID?Math.sign(a):0
 if(vertical)return {x,z:interior(c.z),yaw:(inward(c.z)||Math.cos(c.yaw))>=0?0:Math.PI}
 return {x:interior(c.x),z,yaw:(-inward(c.x)||Math.sin(c.yaw))>=0?Math.PI/2:-Math.PI/2}
}

// Resolve two discs along the car, so the nose and tail clear curbs during a drift.
export function collide(c,impact){
 const limit=(c.map==='city'?LIMIT:184)-1.04
 const half=c.spec.wheelbase*.5
 for(const offset of [-half,half]){
  const x=c.x+Math.sin(c.yaw)*offset,z=c.z-Math.cos(c.yaw)*offset
  if(Math.abs(x)>limit)impact(c,Math.sign(x),0,Math.abs(x)-limit,Math.abs(Math.sin(c.yaw))<.025?0:offset)
  if(Math.abs(z)>limit)impact(c,0,Math.sign(z),Math.abs(z)-limit,Math.abs(Math.cos(c.yaw))<.025?0:offset)
  if(c.map!=='city'||Math.max(Math.abs(x),Math.abs(z))>=GRID*3)continue
  const dx=x-junction(x),dz=z-junction(z),px=Math.abs(dx)-HALF_ROAD,pz=Math.abs(dz)-HALF_ROAD
  if(Math.min(px,pz)<-1.04)continue
  if(px<0&&pz<0){
   const r=Math.hypot(px,pz)
   if(r<1.04)impact(c,-px*Math.sign(dx)/r,-pz*Math.sign(dz)/r,1.04-r,offset)
  }else if(px<pz)impact(c,Math.sign(dx),0,px+1.04,offset)
  else impact(c,0,Math.sign(dz),pz+1.04,offset)
 }
}
