// Keep a shared exclusion zone around BOTH road layers. OSM polylines
// extend 60 cm past their endpoints on the rendered deck. The GPS ribbon
// can be wider and can diverge from the underlying carriageway.
export const deckRadius=s=>s>21500&&s<215300?8.1:s<2000||s>223110?3.5:4.9
const cache=new WeakMap()
function segments(atlas,x,z){
 let cells=cache.get(atlas)
 if(!cells)cache.set(atlas,cells=new Map())
 const i=Math.floor(x/128),j=Math.floor(z/128),key=i*65536+j
 if(cells.has(key))return cells.get(key)
 const records=[],cx=128*i+64,cz=128*j+64
 function add([a,b],[u,v],r){
  if(Math.min(a,u)>cx+84||Math.max(a,u)<cx-84||Math.min(b,v)>cz+84||Math.max(b,v)<cz-84)return
  const dx=u-a,dz=v-b
  records.push({a,b,dx,dz,r,inv:1/(dx*dx+dz*dz||1)})
 }
 for(const f of atlas.nearby(cx,cz,84))if(f.kind===1){
  for(let n=1;n<f.pts.length;n++)add(f.pts[n-1],f.pts[n],Math.hypot(f.attr/8,.6))
 }
 for(let n=1;n<atlas.points.length;n++){
  add(atlas.points[n-1],atlas.points[n],Math.max(deckRadius(atlas.metres[n-1]),deckRadius(atlas.metres[n])))
 }
 if(cells.size>=256)cells.delete(cells.keys().next().value)
 cells.set(key,records)
 return records
}
export function roadsideSpace(atlas,x,z,r=1){
 for(const s of segments(atlas,x,z)){
  const px=x-s.a,pz=z-s.b
  const t=Math.max(0,Math.min(1,(px*s.dx+pz*s.dz)*s.inv))
  if((px-t*s.dx)**2+(pz-t*s.dz)**2<(s.r+r)**2)return false
 }
 return true
}
export function verge(atlas,x,z,dx,dz,width){
 const out=[]
 for(const [type,sign,margin] of [['light',-1,1.35],['tree',1,2.45]]){
  const d=(width/2+margin)*sign,px=x-dz*d,pz=z+dx*d
  if(roadsideSpace(atlas,px,pz,margin-.2))out.push({type,x:px,z:pz})
 }
 return out
}
