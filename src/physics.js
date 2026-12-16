import {locate,track,wrap,N,ds} from './road.js'
import {collide,maps} from './maps.js'
export const specs=[
 {name:'KAIRO GT',power:485,weight:1430,drive:'RWD',color:0xff2607,grip:1,slide:1},
 {name:'STRADA V8',power:590,weight:1580,drive:'RWD',color:0xffad08,grip:.955,slide:1.12},
 {name:'NEBULA RS',power:420,weight:1310,drive:'AWD',color:0x287eff,grip:1.12,slide:.79},
 {name:'BAVARIA S4',power:510,weight:1515,drive:'RWD',color:0xdfe8fa,grip:1.13,slide:.93,assist:true}
]
const clamp=(x,min,max)=>Math.max(min,Math.min(max,x))
const approach=(x,target,rate)=>x+clamp(target-x,-rate,rate)
export const angle=x=>Math.atan2(Math.sin(x),Math.cos(x))
export function reset(c={},spec=specs[0],i=0,map='coast'){
 const p=map==='coast'?track[i]:{x:0,y:0,z:maps.find(m=>m.id===map).z,yaw:0}
 return Object.assign(c,{spec,map,brakeHold:false,driftDir:0,x:p.x,z:p.z,y:p.y,yaw:p.yaw,vx:0,vz:0,omega:0,steer:0,index:i,dist:0,
   speed:0,slip:0,slide:0,load:0,rpm:950,gear:1,crash:0,roll:0,pitch:0,points:0,chain:0,mult:1,grace:0,
   elapsed:0,distance:0,laps:0,lastLap:0})
}
function impact(c,nx,nz,depth){
 c.x-=nx*depth;c.z-=nz*depth
 const normal=c.vx*nx+c.vz*nz
 if(normal<=0)return
 const keep=1-Math.min(.36,normal*.021)
 c.vx=(c.vx-nx*normal*1.16)*keep;c.vz=(c.vz-nz*normal*1.16)*keep
 c.omega*=.5;c.crash=Math.min(1,c.crash+normal*.09)
 if(normal>2)c.chain=c.grace=0
}
// Two contact patches in the body frame. Yaw and steering are positive right.
export function step(c,u,dt){
 const {spec:s,yaw}=c
 let sn=Math.sin(yaw),cs=Math.cos(yaw)
 let v=c.vx*sn-c.vz*cs,w=c.vx*cs+c.vz*sn
 const a=Math.abs(v),speed=Math.hypot(v,w),off=Math.abs(c.dist)>6.6,sign=Math.sign(v)
 const strength=s.assist?1.24:1
 // Foot brake takes priority over throttle and the handbrake. Latch at rest:
 // the player has to release S and press again to request reverse.
 if(!u.brake)c.brakeHold=false
 else if(v>.01||Math.abs(w)>.8&&v>=0||u.gas)c.brakeHold=true
 const brake=c.brakeHold||u.gas&&v<-.15||u.hand&&speed<1.25
 const throttle=brake?0:u.gas?1:u.brake?-1:0
 const hand=u.hand&&!brake
 const steering=u.steer||0
 c.steer=approach(c.steer,steering,dt*(steering?(s.assist?4.7:3.8):7))
 const steer=c.steer*(.035+.53/(1+(a/12)**1.6))
 const slip=Math.atan2(w,Math.max(3,a))
 if(hand&&v>6&&Math.abs(steering)>.12)c.driftDir=Math.sign(steering)
 const sustain=throttle>0&&v>8&&steering*c.driftDir>0&&c.slide>.32
 const kick=hand&&v>5&&c.driftDir?1:sustain?.54:0
 c.slide=approach(c.slide,kick,dt*(brake?12:kick>c.slide?5.6:sustain?1.6:2.45*strength))
 if(!c.slide)c.driftDir=0
 const traction=(off?.72:1)*s.grip
 const engine=Math.min(8.7*s.power/485*1430/s.weight,s.power*630/(s.weight*Math.max(a,1)))
 const drive=throttle>0?engine*(1-c.slide*(s.drive==='AWD'?.46:.55))*(hand?(c.driftDir?.66:.24):1):throttle<0&&v>-10?-5:0
 const drag=(off?1.9:.32)+.00125*a*a+(hand?(u.gas?3.5:7.6):0)
 const accel=brake?0:drive-clamp(v/dt,-drag,drag)
 c.load+=((brake?-5:accel)-c.load)*dt*7
 const fAngle=steer*sign-Math.atan2(w+1.31*c.omega,Math.max(a,3))
 const rAngle=-Math.atan2(w-1.39*c.omega,Math.max(a,3))
 const front=traction*(5.9-.085*c.load)*Math.tanh(fAngle*10)
 const rear=traction*(5.8+.085*c.load)*(1-.76*c.slide*s.slide)*Math.tanh(rAngle*11)
 // Countersteer assist stabilizes slides with keyboard or touch input.
 const assist=clamp(-slip,-.85,.85)
 let yawAccel=(1.31*front-1.39*rear)/1.42-(1.55+c.slide)*c.omega-assist*(3.5+4*c.slide)
 if(a<4)yawAccel+=(v*steer/2.7-c.omega)*9
 c.omega=clamp(c.omega+dt*yawAccel,-1.48,1.48)
 c.yaw=angle(c.yaw+dt*c.omega)
 const lateral=front+rear
 c.roll+=(lateral*.0045-c.roll)*dt*7
 c.pitch+=(c.load*.0035-c.pitch)*dt*7
 const slope=c.map!=='coast'?0:(track[wrap(c.index+1)].y-track[wrap(c.index-1)].y)/(2*ds)
 const longitudinal=accel-slope*9.81*Math.cos(yaw-track[c.index].yaw)*Math.min(1,a/2)
 c.vx+=dt*(sn*longitudinal+cs*lateral)
 c.vz+=dt*(-cs*longitudinal+sn*lateral)
 // Stabilize the body relative to the real travel vector. Under braking
 // remove speed along that vector, avoiding a push across the lane.
 if(brake){
  const decel=(14.1+.0013*speed*speed+(u.hand?4.8:0))*(s.assist?1.08:1)
  const nextSpeed=Math.max(0,speed-decel*dt)
  const turn=dt*c.steer*Math.min(.72,10/Math.max(1,speed),speed*.12)*sign
  const heading=yaw+Math.atan2(w,v)+turn
  c.vx=nextSpeed*Math.sin(heading);c.vz=-nextSpeed*Math.cos(heading)
  c.omega*=Math.exp(-dt*15)
  c.yaw=angle(yaw+turn+dt*(c.omega*.15+slip*10.8*strength))
 }else if(v>4){
  // Ease into a bounded drift. Releasing the steering or countersteering
  // closes the angle faster than holding throttle through the turn.
  const magnitude=Math.hypot(c.vx,c.vz)
  const turnAssist=c.driftDir*c.slide*Math.min(.37,86/Math.max(25,v*v))*strength
  const direction=Math.atan2(c.vx,-c.vz)+dt*turnAssist
  c.vx=magnitude*Math.sin(direction);c.vz=-magnitude*Math.cos(direction)
  const delta=angle(c.yaw-direction)
  const target=c.driftDir*c.slide*(s.assist?.38:.46*s.slide)*clamp((v-4)/7,0,1)
  const control=Math.abs(target)>0||Math.abs(delta)>.085
  if(control){
   const rate=(c.slide>.05?5.4:7.1)*strength
   const blend=1-Math.exp(-rate*dt)
   c.yaw=angle(c.yaw+clamp(target-delta,-.48,.48)*blend)
   c.omega*=Math.exp(-dt*3.25*strength)
  }
 }
 if((brake||!throttle)&&Math.hypot(c.vx,c.vz)<.085){
  c.vx=c.vz=c.omega=0
 }
 c.x+=dt*c.vx;c.z+=dt*c.vz
 let old=c.index
 c.crash=Math.max(0,c.crash-dt*2)
 if(c.map==='coast'){
  Object.assign(c,locate(c.x,c.z,c.index))
  if(Math.abs(c.dist)>7.52){
   const p=track[c.index],side=Math.sign(c.dist)
   impact(c,p.rx*side,p.rz*side,Math.abs(c.dist)-7.52)
  }
 }else collide(c,impact)
 c.speed=Math.hypot(c.vx,c.vz)
 c.slip=c.speed<.1?0:Math.atan2(c.vx*Math.cos(c.yaw)+c.vz*Math.sin(c.yaw),
  Math.max(3,Math.abs(c.vx*Math.sin(c.yaw)-c.vz*Math.cos(c.yaw))))
 c.gear=v<-.45?-1:a<16?1:a<26?2:a<37?3:a<49?4:a<61?5:6
 const revs=clamp(900+a*[0,400,255,184,142,114,94][Math.abs(c.gear)]+(throttle>0?680+1800*c.slide:0),900,7900)
 c.rpm+=(revs-c.rpm)*dt*9
 if(c.speed>.3||c.elapsed)c.elapsed+=dt
 if(c.map==='coast')c.distance+=wrap(c.index-old+Math.floor(N/2))-Math.floor(N/2)
 if(c.distance>=N){c.laps++;c.distance-=N;c.lastLap=c.elapsed;c.elapsed=0}
 const deg=Math.abs(slip)*180/Math.PI
 if(!brake&&v>6&&deg>9&&deg<69&&!off&&c.crash<.1){
  c.grace=1.5;c.mult=Math.min(5,1+Math.floor(c.chain/100))
  c.chain+=dt*deg*c.speed*.52*c.mult
 }else if((c.grace-=dt)<=0){
  c.points+=Math.floor(c.chain);c.chain=0;c.mult=1
 }
}
