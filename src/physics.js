import {locate,track,wrap,N,ds} from './road.js'
export const specs=[
 {name:'KAIRO GT',power:485,weight:1430,drive:'RWD',color:0xff2607,grip:1,slide:1},
 {name:'STRADA V8',power:590,weight:1580,drive:'RWD',color:0xffad08,grip:.955,slide:1.12},
 {name:'NEBULA RS',power:420,weight:1310,drive:'AWD',color:0x287eff,grip:1.12,slide:.79}
]
const clamp=(x,min,max)=>Math.max(min,Math.min(max,x))
const approach=(x,target,rate)=>x+clamp(target-x,-rate,rate)
export const angle=x=>Math.atan2(Math.sin(x),Math.cos(x))
export function reset(c={},spec=specs[0],i=0){
 const p=track[i]
 return Object.assign(c,{spec,x:p.x,z:p.z,y:p.y,yaw:p.yaw,vx:0,vz:0,omega:0,steer:0,index:i,dist:0,
   speed:0,slip:0,slide:0,load:0,rpm:950,gear:1,crash:0,roll:0,pitch:0,points:0,chain:0,mult:1,grace:0,
   elapsed:0,distance:0,laps:0,lastLap:0})
}
// Two contact patches in the body frame. Yaw and steering are positive right.
export function step(c,u,dt){
 const {spec:s,yaw}=c
 let sn=Math.sin(yaw),cs=Math.cos(yaw)
 let v=c.vx*sn-c.vz*cs,w=c.vx*cs+c.vz*sn
 const a=Math.abs(v),off=Math.abs(c.dist)>6.6,sign=Math.sign(v)
 c.steer=approach(c.steer,u.steer,dt*(u.steer?3.45:5.5))
 const brake=u.brake&&v>.5||u.gas&&v<-.5
 const throttle=brake?0:u.gas?1:u.brake?-1:0
 const steer=c.steer*(.035+.53/(1+(a/12)**1.6))
 const slip=Math.atan2(w,Math.max(3,a))
 const kick=(u.hand?1:throttle>0&&a>7?clamp((Math.abs(slip)-.092)*2.85,0,.8):0)
 c.slide=approach(c.slide,kick,dt*(kick>c.slide?4:1.25))
 const traction=(off?.59:1)*s.grip
 const engine=Math.min(8.7*s.power/485*1430/s.weight,s.power*630/(s.weight*Math.max(a,1)))
 const drive=throttle>0?engine*(1-c.slide*.43*(s.drive==="AWD"?.48:1)):throttle<0&&v>-10?-5:0
 const drag=(off?1.9:.32)+.00125*a*a+(brake?11:0)+(u.hand?5:0)
 const accel=drive-clamp(v/dt,-drag,drag)
 c.load+=(accel-c.load)*dt*7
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
 const slope=(track[wrap(c.index+1)].y-track[wrap(c.index-1)].y)/(2*ds)
 const longitudinal=accel-slope*9.81*Math.cos(yaw-track[c.index].yaw)*Math.min(1,a/2)
 c.vx+=dt*(sn*longitudinal+cs*lateral)
 c.vz+=dt*(-cs*longitudinal+sn*lateral)
 c.x+=dt*c.vx;c.z+=dt*c.vz
 let old=c.index
 Object.assign(c,locate(c.x,c.z,c.index))
 c.crash=Math.max(0,c.crash-dt*2)
 if(Math.abs(c.dist)>7.52){
   const p=track[c.index],side=Math.sign(c.dist),push=c.dist-7.52*side
   c.x-=p.rx*push;c.z-=p.rz*push
   const impact=c.vx*p.rx+c.vz*p.rz
   if(impact*side>0){
    const keep=1-Math.min(.36,Math.abs(impact)*.021)
    c.vx=(c.vx-p.rx*impact*1.24)*keep;c.vz=(c.vz-p.rz*impact*1.24)*keep
    c.omega*=.5;c.crash=Math.min(1,c.crash+Math.abs(impact)*.09)
    if(Math.abs(impact)>2)c.chain=c.grace=0
   }
 }
 c.speed=Math.hypot(c.vx,c.vz)
 c.slip=slip
 c.gear=v<-.45?-1:a<16?1:a<26?2:a<37?3:a<49?4:a<61?5:6
 const revs=clamp(900+a*[0,400,255,184,142,114,94][Math.abs(c.gear)]+(throttle>0?680+1800*c.slide:0),900,7900)
 c.rpm+=(revs-c.rpm)*dt*9
 if(c.speed>.3||c.elapsed)c.elapsed+=dt
 c.distance+=wrap(c.index-old+Math.floor(N/2))-Math.floor(N/2)
 if(c.distance>=N){c.laps++;c.distance-=N;c.lastLap=c.elapsed;c.elapsed=0}
 const deg=Math.abs(slip)*180/Math.PI
 if(v>6&&deg>9&&deg<69&&!off&&c.crash<.1){
  c.grace=1.5;c.mult=Math.min(5,1+Math.floor(c.chain/160))
  c.chain+=dt*deg*c.speed*.42*c.mult
 }else if((c.grace-=dt)<=0){
  c.points+=Math.floor(c.chain);c.chain=0;c.mult=1
 }
}
