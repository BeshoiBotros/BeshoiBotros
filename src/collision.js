import {clamp} from './vehicles.js'

// Each face stores permanent crush at three stations, in local coordinates.
// The front faces -Z. Side stations run from the headlights to the tail.
export function damageState(){
 return {front:[0,0,0],rear:[0,0,0],left:[0,0,0],right:[0,0,0],
  revision:0,peak:0,side:'',disabled:false,last:null}
}
function dent(state,side,position,change){
 // Energy scales with squared normal delta-v, not road speed.
 const energy=(Math.max(0,change-1.25)/23)**2
 if(energy<.001)return
 const face=state[side],radius=.43+.55*Math.min(1,Math.sqrt(energy))
 for(let i=0;i<3;i++){
  const weight=Math.exp(-(((i-1-position)/radius)**2))
  face[i]=Math.min(1,Math.hypot(face[i],Math.sqrt(Math.min(energy,1.45)*weight)))
  if(face[i]>=state.peak){state.peak=face[i];state.side=side}
 }
}
function imprint(state,nx,nz,x,z,change){
 if(change<2)return
 dent(state,nz<0?'front':'rear',x,change*Math.abs(nz))
 dent(state,nx<0?'left':'right',z,change*Math.abs(nx))
 state.revision++
 if(state.peak>.91)state.disabled=true
}

// nx,nz points from the driver into the obstacle. A missing second body
// represents a rigid wall. arm is the signed front/rear contact offset.
export function impact(c,nx,nz,depth,arm,other){
 const sin=Math.sin(c.yaw),cos=Math.cos(c.yaw)
 const lateral=cos*nx+sin*nz,longitudinal=sin*nx-cos*nz
 const half=(c.spec.size?.[0]??4.9)/2,width=(c.spec.size?.[1]??1.9)/2
 const reach=half-width
 arm??=reach*clamp(longitudinal*6,-1,1)
 const rx=arm*sin+width*nx,rz=-arm*cos+width*nz
 const lever=rx*nz-rz*nx
 const otherMass=other?.spec.mass
 const inv=1/c.spec.mass,invOther=other?1/otherMass:0
 const dx=c.vx-(other?.vx??0),dz=c.vz+(other?.v??0)
 const closing=dx*nx+dz*nz+c.omega*lever
 const share=inv/(inv+invOther)
 c.x-=nx*depth*share;c.z-=nz*depth*share
 if(other){
  other.x+=nx*depth*(1-share)
  other.z+=nz*depth*(1-share)
 }
 if(closing<=0)return
 const restitution=.035+.22*Math.exp(-closing/6)
 const impulse=(1+restitution)*closing/(inv+invOther+lever*lever/c.spec.inertia)
 const tangentArm=rx*nx+rz*nz
 const tangent=dx*(-nz)+dz*nx+(c.omega-impulse*lever/c.spec.inertia)*tangentArm
 const friction=clamp(tangent/(inv+invOther+tangentArm**2/c.spec.inertia),-.24*impulse,.24*impulse)
 const jx=nx*impulse-nz*friction,jz=nz*impulse+nx*friction
 c.vx-=jx*inv;c.vz-=jz*inv
 c.omega=clamp(c.omega-(rx*jz-rz*jx)/c.spec.inertia,-5,5)
 const change=impulse*inv
 if(other){
  other.v-=jz*invOther;other.vx+=jx*invOther
  if(closing>1)brakeAfterHit(other,impulse*invOther)
  imprint(other.damage,-nx,-nz,-nx,-nz,impulse*invOther)
 }
 c.crash=Math.min(1,c.crash+change*.09)
 if(change>=2){
  c.chain=c.grace=0
  imprint(c.damage,lateral,-longitudinal,lateral,clamp(-arm/reach,-1,1),change)
  c.damage.last={x:c.x+rx,z:c.z+rz,nx,nz,change,closing}
 }
}

function brakeAfterHit(d,change){
 d.recovery=Math.max(d.recovery,Math.min(2.6,.3+change*.14))
 d.target=d.lane;d.signal=0;d.yielding=0
 d.cooldown=3
}

// Traffic uses lane-aligned capsules. Forward speed v points along -Z.
export function secondary(a,b){
 const dx=b.x-a.x,dz=b.z-a.z
 const limit=(a.spec.width+b.spec.width)/2
 const half=(a.spec.length+b.spec.length)/2
 if(Math.abs(dx)>=limit||Math.abs(dz)>=half)return
 const offset=dz-clamp(dz,limit-half,half-limit)
 const len=Math.hypot(dx,offset)
 if(len>=limit)return
 const nx=len?dx/len:Math.sign(a.vx-b.vx)||1,nz=len?offset/len:0
 const invA=1/a.spec.mass,invB=1/b.spec.mass
 const correction=(limit-len)/(invA+invB)
 a.x-=nx*correction*invA;a.z-=nz*correction*invA
 b.x+=nx*correction*invB;b.z+=nz*correction*invB
 const closing=(a.vx-b.vx)*nx+(b.v-a.v)*nz
 if(closing<=0)return
 const impulse=1.04*closing/(invA+invB)
 a.vx-=nx*impulse*invA;a.v+=nz*impulse*invA
 b.vx+=nx*impulse*invB;b.v-=nz*impulse*invB
 if(closing>1){
  brakeAfterHit(a,impulse*invA)
  brakeAfterHit(b,impulse*invB)
 }
 imprint(a.damage,nx,nz,nx,nz,impulse*invA)
 imprint(b.damage,-nx,-nz,-nx,-nz,impulse*invB)
}
