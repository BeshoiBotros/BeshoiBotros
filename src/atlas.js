import {newTraffic,advanceTraffic} from './traffic.js'
// EPSG:32636 metres, with +Z south and the first point of Tahrir as origin.
export const tileSize=256
export const stops=[
 ['ميدان التحرير',0],['كوبري ١٥ مايو',2670],['محور ٢٦ يوليو',8800],
 ['بداية الصحراوي',24500],['منتصف الرحلة',112000],['مدخل إسكندرية',210000],
 ['الكورنيش',221700],['البحر عند قايتباي',-1],
 ['برج القاهرة',-1059,-191],['الأهرامات',-9867,7063],['مدينة نصر',10501,-1226],
 ['القاهرة الجديدة',24526,2825],['مصر الجديدة',8821,-5042],['المعادي',2143,9381],
 ['شبرا',918,-5161],['الشيخ زايد',-24162,967],['٦ أكتوبر',-28625,7762],
 ['محطة الرمل',-125157,-130953],['ستانلي',-120571,-134655],['سموحة',-121011,-132558],
 ['المنتزه',-114049,-139582],['العجمي',-139101,-120753]
]
const key=(i,j)=>65536*i+j
export const grid=x=>Math.floor(x/tileSize)
function segment(x,z,a,b){
 const dx=b[0]-a[0],dz=b[1]-a[1]
 const t=Math.max(0,Math.min(1,((x-a[0])*dx+(z-a[1])*dz)/(dx*dx+dz*dz||1)))
 const px=a[0]+dx*t,pz=a[1]+dz*t
 return {x:px,z:pz,t,d:Math.hypot(px-x,pz-z),yaw:Math.atan2(dx,-dz)}
}
export class Atlas{
 constructor(buffer){
  const bytes=this.bytes=new DataView(buffer)
  const header=bytes.getUint32(0,true)
  Object.assign(this,JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,header))))
  this.tiles=new Map();this.cache=new Map()
  for(let p=header+4;p<buffer.byteLength;){
   const i=bytes.getInt16(p,true),j=bytes.getInt16(p+2,true),n=bytes.getUint32(p+4,true)
   this.tiles.set(key(i,j),[p+8,p+8+n]);p+=n+8
  }
  this.metres=[0]
  for(let i=1;i<this.points.length;i++){
   const [x,z]=this.points[i],a=this.points[i-1]
   this.metres.push(this.metres[i-1]+Math.hypot(x-a[0],z-a[1]))
  }
  this.factor=this.length/this.metres.at(-1)
  this.metres=this.metres.map(x=>x*this.factor)
  this.directions=this.steps.map(([i,name,turn])=>({s:this.metres[i],name,turn}))
 }
 tile(i,j){
  const k=key(i,j),range=this.tiles.get(k)
  if(!range)return []
  if(this.cache.has(k))return this.cache.get(k)
  const features=[],bytes=this.bytes
  for(let p=range[0];p<range[1];){
   const kind=bytes.getUint8(p),attr=bytes.getUint8(p+1),n=bytes.getUint16(p+2,true)
   p+=4
   const pts=[]
   let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity
   for(let a=0;a<n;a++,p+=4){
    const x=i*256+bytes.getInt16(p,true)/4,z=j*256+bytes.getInt16(p+2,true)/4
    left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,z);bottom=Math.max(bottom,z)
    pts.push([x,z])
   }
   features.push({kind,attr,pts,left,top,right,bottom})
  }
  if(this.cache.size>150)this.cache.delete(this.cache.keys().next().value)
  this.cache.set(k,features)
  return features
 }
 nearby(x,z,r=60){
  const list=[]
  for(let i=grid(x-r-180);i<=grid(x+r+180);i++)
   for(let j=grid(z-r-180);j<=grid(z+r+180);j++)
    for(const f of this.tile(i,j))
     if(f.left<=x+r&&f.right>=x-r&&f.top<=z+r&&f.bottom>=z-r)list.push(f)
  return list
 }
 nearest(x,z){
  let best={d:Infinity}
  for(let i=1;i<this.points.length;i++){
   const a=this.points[i-1],b=this.points[i]
   if(Math.min(a[0],b[0])>x+best.d||Math.max(a[0],b[0])<x-best.d||
     Math.min(a[1],b[1])>z+best.d||Math.max(a[1],b[1])<z-best.d)continue
   const q=segment(x,z,a,b)
   if(q.d<best.d)best={...q,s:this.metres[i-1]+q.t*(this.metres[i]-this.metres[i-1]),index:i-1}
  }
  return best
 }
 at(s){
  s=Math.min(this.length,Math.max(0,s))
  let lo=0,hi=this.points.length-1
  while(lo+1<hi){
   const mid=(lo+hi)>>1
   if(this.metres[mid]<=s)lo=mid
   else hi=mid
  }
  const a=this.points[lo],b=this.points[hi],t=(s-this.metres[lo])/(this.metres[hi]-this.metres[lo]||1)
  return {x:a[0]+(b[0]-a[0])*t,z:a[1]+(b[1]-a[1])*t,yaw:Math.atan2(b[0]-a[0],a[1]-b[1]),s}
 }
 road(x,z,near){
  let best={d:Infinity}
  for(const f of near)if(f.kind===1){
   for(let i=1;i<f.pts.length;i++){
    const q=segment(x,z,f.pts[i-1],f.pts[i])
    if(q.d<best.d)best={...q,width:f.attr/4}
   }
  }
  return best
 }
 spawn(id){
  const [,x,z]=stops[id]
  if(z===undefined)return this.at(x===-1?this.length-8:x)
  return this.road(x,z,this.nearby(x,z,700))
 }
}
export function locateTrip(c,atlas,pos){
 c.x=pos.x;c.z=pos.z;c.yaw=pos.yaw
 c.trip={atlas}
 refresh(c)
}
function refresh(c){
 const t=c.trip
 t.anchor=[c.x,c.z];t.near=t.atlas.nearby(c.x,c.z,180)
 t.blocks=t.near.filter(f=>f.kind===2||f.kind===3)
 t.guide=t.atlas.nearest(c.x,c.z)
 t.road=t.atlas.road(c.x,c.z,t.near)
 t.surface=t.guide.d<9||t.road.d<t.road.width/2+1
}
// Work in a local road frame for longitudinal car-following and contacts.
// Convert the impulse back to world coordinates without steering the player.
function desertTraffic(c,t,impact,dt){
 const q=t.guide
 if(q.s<22000||q.s>214900||q.d>55){t.driver=null;return}
 const sin=Math.sin(q.yaw),cos=Math.cos(q.yaw)
 const x=2+(c.x-q.x)*cos+(c.z-q.z)*sin
 const z=-q.s-(c.x-q.x)*sin+(c.z-q.z)*cos
 if(!t.driver){
  const traffic=newTraffic()
  traffic.openSides=true
  for(const d of traffic.vehicles)d.z+=z
  t.driver={traffic}
 }
 const d=t.driver
 Object.assign(d,{x,z,spec:c.spec,yaw:c.yaw-q.yaw,vx:c.vx*cos+c.vz*sin,vz:-c.vx*sin+c.vz*cos,
  chain:c.chain,grace:c.grace,crash:c.crash,damage:c.damage,omega:c.omega})
 const hit=c.damage.last
 advanceTraffic(d,dt,impact)
 c.x+=(d.x-x)*cos-(d.z-z)*sin;c.z+=(d.x-x)*sin+(d.z-z)*cos
 c.vx=d.vx*cos-d.vz*sin;c.vz=d.vx*sin+d.vz*cos
 c.omega=d.omega;c.crash=d.crash;c.chain=d.chain;c.grace=d.grace
 if(c.damage.last!==hit){
  const h=c.damage.last,dx=h.x-x,dz=h.z-z
  h.x=c.x+dx*cos-dz*sin;h.z=c.z+dx*sin+dz*cos
  const nx=h.nx
  h.nx=nx*cos-h.nz*sin;h.nz=nx*sin+h.nz*cos
 }
}
export function travel(c,impact,dt){
 const t=c.trip
 if(Math.hypot(c.x-t.anchor[0],c.z-t.anchor[1])>2.5)refresh(c)
 desertTraffic(c,t,impact,dt)
 // Bridge and tunnel centre lines have priority over the flat polygons.
 if(t.guide.d<3.5)return
 const sn=Math.sin(c.yaw),cs=Math.cos(c.yaw)
 for(const list of [t.blocks,t.parked??[]])for(const f of list){
  if(c.x<f.left-4||c.x>f.right+4||c.z<f.top-4||c.z>f.bottom+4)continue
  if(f.kind===3&&t.surface)continue
  for(const arm of [-1.32,1.32]){
   const x=c.x+arm*sn,z=c.z-arm*cs
   for(let i=0,j=f.pts.length-1;i<f.pts.length;j=i++){
    const q=segment(x,z,f.pts[j],f.pts[i])
    if(q.d<.98&&q.d>.0001)impact(c,(q.x-x)/q.d,(q.z-z)/q.d,.98-q.d,arm)
   }
  }
 }
}
