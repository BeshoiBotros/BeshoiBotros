// Straight-line automatic VTOL flight in the atlas' local metre coordinates.
// Mach 1 uses a fixed reference atmosphere at 20 °C.
export const SONIC=343
const liftTime=6,accel=38
const smooth=t=>t*t*(3-2*t)
const blend=(a,b,t)=>a+(b-a)*t
const turn=(a,b,t)=>a+Math.atan2(Math.sin(b-a),Math.cos(b-a))*t
export function planFlight(start,end,name){
 const dx=end.x-start.x,dz=end.z-start.z,length=Math.hypot(dx,dz)
 if(!(length>=50)||!Number.isFinite(length)||!Number.isFinite(end.yaw))return null
 const peak=Math.min(SONIC,Math.sqrt(accel*length)),ramp=peak/accel
 const cruise=Math.max(0,length/peak-ramp)
 return {start:{x:start.x,z:start.z,yaw:start.yaw},end,name,length,yaw:Math.atan2(dx,-dz),peak,ramp,
  cruise,duration:2*(liftTime+ramp)+cruise,time:0}
}
export function flightState(f,t){
 const {length,start,end,ramp,duration,peak,cruise}=f
 t=Math.min(duration,Math.max(0,t))
 const lift=Math.min(1,t/liftTime,(duration-t)/liftTime)
 const altitude=310*smooth(lift),deploy=smooth(Math.max(0,Math.min(1,(lift-.47)/.48)))
 const dt=t-liftTime,left=duration-t-liftTime
 const speed=Math.max(0,Math.min(dt*accel,peak,left*accel))
 const dist=dt<=0?0:left<=0?length:dt<ramp?.5*accel*dt*dt:
  left<ramp?length-.5*accel*left*left:peak*(dt-ramp/2)
 const yaw=dt<0?turn(start.yaw,f.yaw,smooth(lift)):left<0?turn(end.yaw,f.yaw,smooth(lift)):f.yaw
 const phase=dt<0?'إقلاع':left<=0?'هبوط':dt<ramp?'تسارع':dt<ramp+cruise?'ماخ ١':'تباطؤ'
 return {x:blend(start.x,end.x,dist/length),z:blend(start.z,end.z,dist/length),y:altitude,yaw,deploy,
  speed,phase,dist,remaining:duration-t,vertical:310*6*lift*(1-lift)/liftTime*(dt<0?1:-1)}
}
export function advanceFlight(c,dt){
 const f=c.flight
 f.time=Math.min(f.duration,f.time+dt)
 const p=flightState(f,f.time)
 f.pose=p
 Object.assign(c,{x:p.x,y:p.y,z:p.z,yaw:p.yaw,speed:Math.hypot(p.speed,p.vertical),
  throttle:.5+.5*p.speed/SONIC,rpm:2700+4400*p.speed/SONIC,
  pitch:.12*p.vertical/78,roll:0,vx:Math.sin(p.yaw)*p.speed,vz:-Math.cos(p.yaw)*p.speed})
 c.elapsed+=dt
 return f.time>=f.duration
}
