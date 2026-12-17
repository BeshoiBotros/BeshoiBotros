import {travel} from './atlas.js'
import {impact,damageState} from './collision.js'
import {advanceTraffic,newTraffic} from './traffic.js'
import {locate,track,wrap,N,ds} from './road.js'
import {collide,maps} from './maps.js'
import {dynamics,newTyres} from './dynamics.js'
import {specs} from './vehicles.js'
export {specs}
export const angle=x=>Math.atan2(Math.sin(x),Math.cos(x))
export function reset(c={},spec=specs[0],i=0,map='coast'){
 const p=map==='coast'?track[i]:{x:0,y:0,z:maps.find(m=>m.id===map).z,yaw:0}
 return Object.assign(c,{spec,map,trip:null,damage:damageState(),traffic:map==='highway'?newTraffic():null,mode:c.mode??"road",brakeHold:false,reverse:false,initialized:false,tyres:newTyres(),rack:0,lat:0,split:0,shift:0,shiftLock:0,throttle:0,brake:0,hand:0,driftTime:0,abs:false,tc:false,esc:false,x:p.x,z:p.z,y:p.y,yaw:p.yaw,vx:0,vz:0,omega:0,steer:0,index:i,dist:0,
   speed:0,slip:0,slide:0,load:0,rpm:950,gear:1,manual:c.manual??false,requestedGear:0,gearWarning:0,gearLimit:0,crash:0,roll:0,pitch:0,rollRate:0,pitchRate:0,points:0,chain:0,mult:1,grace:0,
   elapsed:0,distance:0,laps:0,lastLap:0})
}
export function step(c,u,dt){
 const coast=c.map==='coast',off=coast&&Math.abs(c.dist)>6.6
 const p=track[c.index]
 const grade=coast?(track[wrap(c.index+1)].y-track[wrap(c.index-1)].y)/(2*ds):0
 const surface=c.trip&&!c.trip.surface?.56:off?.62:c.map==='city'?.88:1
 if(c.damage.disabled){
  c.throttle=0
  c.reverse=false
  c.brakeHold=true
  u={steer:u.steer,brake:1}
 }
 dynamics(c,u,dt,surface,{x:grade*p.rz,z:-grade*p.rx})
 c.yaw=angle(c.yaw)
 let old=c.index
 c.crash=Math.max(0,c.crash-dt*2)
 if(c.map==='coast'){
  Object.assign(c,locate(c.x,c.z,c.index))
  const sideLimit=7.52-Math.abs(Math.sin(c.yaw-track[c.index].yaw))*c.spec.wheelbase*.5
  if(Math.abs(c.dist)>sideLimit){
   const p=track[c.index],side=Math.sign(c.dist)
   impact(c,p.rx*side,p.rz*side,Math.abs(c.dist)-sideLimit)
  }
 }else if(c.traffic)advanceTraffic(c,dt,impact)
 else if(c.trip)travel(c,impact,dt)
 else if(c.map!=='egypt')collide(c,impact)
 c.speed=Math.hypot(c.vx,c.vz)
 c.slip=c.speed<.1?0:Math.atan2(c.vx*Math.cos(c.yaw)+c.vz*Math.sin(c.yaw),
  Math.max(3,Math.abs(c.vx*Math.sin(c.yaw)-c.vz*Math.cos(c.yaw))))
 if(c.speed>.3||c.elapsed)c.elapsed+=dt
 if(c.map==='coast')c.distance+=wrap(c.index-old+Math.floor(N/2))-Math.floor(N/2)
 if(c.distance>=N){c.laps++;c.distance-=N;c.lastLap=c.elapsed;c.elapsed=0}
 const deg=Math.abs(c.slip)*180/Math.PI
 const rearSlip=Math.max(Math.abs(c.tyres[2].slip),Math.abs(c.tyres[3].slip))
 if(!c.brake&&rearSlip>.105&&c.vx*Math.sin(c.yaw)-c.vz*Math.cos(c.yaw)>6&&deg>9&&deg<69&&!off&&c.crash<.1){
  c.grace=1.5;c.mult=Math.min(5,1+Math.floor(c.chain/100))
  c.chain+=dt*deg*c.speed*.52*c.mult
 }else if((c.grace-=dt)<=0){
  c.points+=Math.floor(c.chain);c.chain=0;c.mult=1
 }
}
