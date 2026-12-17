import * as T from 'three'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
export const V=(...p)=>new T.Vector3(...p)
export const mat=(color,metalness=.15,roughness=.45,extra={})=>new T.MeshStandardMaterial({color,metalness,roughness,side:T.DoubleSide,...extra})
export function canvas(w,h,draw){
 const c=document.createElement('canvas');c.width=w;c.height=h;draw(c.getContext('2d'),w,h)
 const tex=new T.CanvasTexture(c);tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=4;return tex
}
export function mesh(root,geo,m,x=0,y=0,z=0){
 const item=new T.Mesh(geo,m);item.position.set(x,y,z);root.add(item);return item
}
export function strip(root,grid,m){
 const pts=[],ix=[],n=grid[0].length
 grid.forEach((row,i)=>row.forEach((p,j)=>{
   pts.push(...p);let k=i*n+j
   if(i*j)ix.push(k-n-1,k-n,k,k-n-1,k,k-1)
 }))
 const geo=new T.BufferGeometry()
 geo.setAttribute('position',new T.Float32BufferAttribute(pts,3));geo.setIndex(ix);geo.computeVertexNormals()
 return mesh(root,geo,m)
}
export function batch(root){
 const groups=new Map()
 for(const k of [...root.children]){
  if(!k.isMesh||k.material.transparent)continue
  k.updateMatrix()
  const g=k.geometry.index?k.geometry.toNonIndexed():k.geometry.clone()
  g.deleteAttribute('uv');g.applyMatrix4(k.matrix)
  if(k.material.map)continue
  if(!groups.has(k.material))groups.set(k.material,[])
  groups.get(k.material).push(g);root.remove(k)
 }
 for(const [m,geos] of groups)mesh(root,mergeGeometries(geos),m)
}
