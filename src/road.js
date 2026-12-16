import { CatmullRomCurve3,Vector3 } from 'three'
const path=new CatmullRomCurve3([
[0,0],[1,-80],[38,-160],[32,-222],[-55,-305],[-73,-394],[-169,-448],[-262,-410],[-258,-336],[-160,-272],[-166,-204],[-252,-195],[-371,-251],[-463,-221],[-490,-113],[-426,-32],[-325,-62],[-263,1],[-321,82],[-445,112],[-458,190],[-363,295],[-244,313],[-147,256],[-60,271],[23,212],[12,100]
].map(([x,z])=>new Vector3(x,0,z)),true)
path.arcLengthDivisions=4000
export const length=path.getLength(), N=Math.round(length/2), ds=length/N
export const height=(x,z)=>53+3*Math.cos(z*.013)-x*.045+3*Math.sin(x*.014+z*.004)
export const wrap=i=>(i%N+N)%N
export const track=path.getSpacedPoints(N).slice(0,N).map(({x,z},i)=>{
 const t=path.getTangentAt(i/N)
 return {x,z,y:height(x,z),rx:-t.z,rz:t.x,yaw:Math.atan2(t.x,-t.z)}
})
export function locate(x,z,hint){
 let best=Infinity,index=0,dist,along
 for(let j=hint==null?0:hint-7;j<(hint==null?N:hint+8);j++){
  const i=wrap(j),p=track[i],a=x-p.x,b=z-p.z,d=a*a+b*b
  if(d<best){index=i; best=d; dist=a*p.rx+b*p.rz; along=a*p.rz-b*p.rx}
 }
 const p=track[index],q=track[wrap(index+Math.sign(along))]
 return {index,dist,y:p.y+(q.y-p.y)*Math.abs(along)/ds}
}
export function point(i,offset=0,h=0){
 const p=track[wrap(i)]
 return new Vector3(p.x+p.rx*offset,p.y+h,p.z+p.rz*offset)
}
