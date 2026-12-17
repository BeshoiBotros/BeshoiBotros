import {vehicleSpec} from './fleet.js'
import {damageState,secondary} from './collision.js'
import {clamp,approach} from './vehicles.js'

// Coordinates are metres. The player travels towards negative Z. Traffic
// decisions run at 10 Hz, with motion and contact resolved every physics tick.
export const lanes=[-4,0,4,8],edges=[-7.4,12.6]
const laneOf=x=>clamp(Math.round(x/4)+1,0,3)
const pace=[31,27,24,21]
const wraps=1080
const rng=t=>(t.seed=Math.imul(t.seed,1664525)+1013904223>>>0)/4294967296

function driver(t,id,lane,z){
 const bias=rng(t)*5-2.5
 return {id,spec:vehicleSpec(id),damage:damageState(),recovery:0,lane,target:lane,x:lanes[lane],z,bias,v:pace[lane]+bias,
  a:0,vx:0,signal:0,braking:false,delay:0,cooldown:0,yielding:0,passed:false}
}
export function newTraffic(){
 const t={seed:461,vehicles:[],time:0,next:0,signal:0,blink:false,until:0,
  horn:0,request:0,recipient:null,reply:'',replyUntil:0,passes:0}
 for(let row=-5;row<=5;row++)for(let lane=0;lane<4;lane++){
  // Leave one lane open in each group. Stagger the gaps so the
  // whole route is usable without a permanently empty passing lane.
  if(lane===(row+8)%4)continue
  // Seed the first approaching vehicles within the rear and side mirrors.
  let z=row===0?[-43,-64,-31,-51][lane]:-row*98-12-rng(t)*36
  if(row===-1)z=[24,39,17,32][lane]
  t.vehicles.push(driver(t,t.vehicles.length,lane,z))
 }
 return t
}
export function indicate(c,side){
 c=c.trip?.driver??c
 const t=c.traffic
 if(!t)return
 t.signal=t.signal===side?0:side
 t.from=laneOf(c.x)
 t.to=t.from+t.signal
 t.since=t.time;t.until=t.time+7;t.next=t.time
 t.reply='';t.blocked=false
}
export function honk(c){
 c=c.trip?.driver??c
 const t=c.traffic
 if(!t)return
 // Address one driver at the instant of the honk. A car that comes
 // into range later must not inherit this request.
 const here=laneOf(c.x)
 let range=clamp(65+Math.max(0,-c.vz-20)*3,80,190)
 t.recipient=null
 for(const d of t.vehicles){
  const ahead=c.z-d.z
  if(ahead>0&&ahead<range&&occupies(d,here)){t.recipient=d;range=ahead}
 }
 t.horn=.32;t.request=3.2;t.next=t.time
}

const occupies=(d,lane)=>d.lane===lane||d.target===lane
function safe(t,c,d,lane){
 if(lane<0||lane>3)return false
 if(t.request>0&&t.signal&&lane===t.to&&Math.abs(d.z-c.z)<85)return false
 // Check closing speeds on both ends of the gap, including anyone
 // already indicating into it. Reserve the gap for the whole manoeuvre.
 function clearance(z,v){
  const gap=d.z-z
  return Math.abs(gap)>10+Math.max(0,gap>0?d.v-v:v-d.v)*2.2
 }
 if(Math.abs(c.x-lanes[lane])<2.7&&!clearance(c.z,-c.vz))return false
 return t.vehicles.every(o=>o===d||!occupies(o,lane)||clearance(o.z,o.v))
}
function respond(t,text){
 t.reply=text;t.replyUntil=t.time+1.35
}
function decide(t,c){
 const here=laneOf(c.x),intent=t.request>0&&t.signal&&t.to>=0&&t.to<4
 const speed=-c.vz
 for(const d of t.vehicles){
  if(d.recovery||d.damage.disabled)continue
  const ahead=c.z-d.z
  const leave=t.request>0&&d===t.recipient&&ahead>0&&occupies(d,here)
  const merge=intent&&occupies(d,t.to)&&ahead>-65&&ahead<=0
  let goal=pace[d.yielding>0?d.lane:d.target]+d.bias
  let leader=Infinity,slow=0
  function follow(gap,v){
   if(gap>0&&gap<leader){leader=gap;slow=v}
  }
  for(const o of t.vehicles){
   if(o!==d&&(occupies(o,d.lane)||occupies(o,d.target)))follow(d.z-o.z,o.v)
  }
  if(Math.min(Math.abs(c.x-lanes[d.lane]),Math.abs(c.x-lanes[d.target]))<2.15)follow(-ahead,speed)
  if(merge){
   // The adjacent follower opens a gap without slamming on the brakes.
   goal=Math.max(0,Math.min(goal,speed+(-ahead-23)*.35))
   if(ahead>-38)respond(t,'بيسيب لك مسافة')
  }
  // A new signal or fast approach may invalidate the gap before the
  // wheels start to turn. Cancel while there is still room to wait.
  if(d.signal&&d.x===lanes[d.lane]&&!safe(t,c,d,d.target)){
   d.target=d.lane;d.signal=0;d.cooldown=.45;d.yielding=0
  }
  if(!d.recovery&&d.lane===d.target&&d.cooldown<=0){
   // Keep the traffic pattern predictable near the player. Distant
   // drivers can still pass each other independently.
   const overtake=Math.abs(ahead)>190&&leader<47&&slow<goal-2&&d.lane>0
   if(leave||overtake){
    const sides=intent&&leave?[-t.signal,t.signal]:overtake?[-1,1]:[1,-1]
    const lane=sides.map(s=>d.lane+s).find(l=>safe(t,c,d,l))
    if(lane!==undefined){
     d.target=lane;d.signal=Math.sign(lane-d.lane)
     d.delay=leave?.14:.29
     if(leave){d.yielding=3;respond(t,'بيفتح لك الطريق')}
    }else if(leave){
     respond(t,'الحارة مشغولة')
    }
   }
  }
  if(d.signal&&leave)respond(t,'بيفتح لك الطريق')
  // Desired clearance grows with speed and positive closing velocity.
  const gap=Math.max(.2,leader-4.65)
  const wanted=2.5+Math.max(0,d.v*1.08+d.v*(d.v-slow)/5.8)
  const free=clamp((goal-d.v)*.85,-3.5,2)
  d.a=clamp(free-2*(wanted/gap)**2,-9,2)
  d.braking=d.a<-.85
 }
}
function recycle(t,c,d){
 // Replace vehicles well outside the fog, on whichever end of the
 // stream is empty. Never spawn a car in a reserved gap.
 const z=c.z+(d.z>c.z?-1:1)*(wraps/2-3-rng(t)*26)
 const gaps=lanes.map((_,l)=>t.vehicles.reduce((n,o)=>o===d||!occupies(o,l)?n:Math.min(n,Math.abs(z-o.z)),Infinity))
 const lane=gaps[d.lane]>45?d.lane:gaps.indexOf(Math.max(...gaps))
 if(t.recipient===d)t.recipient=null
 Object.assign(d,driver(t,d.id,lane,z))
}
function contact(c,d,impact){
 if(Math.abs(c.z-d.z)>5.4||Math.abs(c.x-d.x)>4)return
 const sx=Math.sin(c.yaw),sz=-Math.cos(c.yaw)
 const size=c.spec.size
 const radius=size?size[1]/2:.94
 const limit=radius+d.spec.width/2,arm=size?size[0]/2-radius:c.spec.wheelbase*.5
 const span=(d.spec.length-d.spec.width)/2
 // Resolve the deepest contact once. Prefer the centre for a parallel
 // sideswipe so a broad contact doesn't introduce an artificial spin.
 let best=limit,normal
 for(const k of [0,-1,1]){
  const x=c.x+sx*k*arm,z=c.z+sz*k*arm
  const dx=d.x-x,dz=clamp(z,d.z-span,d.z+span)-z
  const len=Math.hypot(dx,dz)
  if(len>=best||len<1e-8)continue
  best=len;normal=[dx/len,dz/len,k*arm]
 }
 if(normal)impact(c,normal[0],normal[1],limit-best,normal[2],d)
}
export function advanceTraffic(c,dt,impact){
 const t=c.traffic
 t.time+=dt;t.horn=Math.max(0,t.horn-dt);t.request=Math.max(0,t.request-dt)
 if(!t.request)t.recipient=null
 if(t.signal&&(t.time>t.until||(c.x-lanes[t.from])*t.signal>3.2))t.signal=0
 t.blink=!!t.signal&&(t.time-t.since)%.7<.37
 if(t.time>=t.next){decide(t,c);t.next=t.time+.1}
 for(const d of t.vehicles){
  if(Math.abs(d.z-c.z)>wraps/2){recycle(t,c,d);continue}
  d.delay-=dt;d.cooldown-=dt;d.yielding-=dt
  // After impact, let the car move under the impulse, then brake and
  // settle into the closest lane. A wreck remains stopped until recycled.
  if(d.recovery>0||d.damage.disabled){
   d.recovery=Math.max(0,d.recovery-dt)
   d.v=approach(d.v,0,dt*6)
   d.braking=true
   d.x=clamp(d.x+d.vx*dt,lanes[0],lanes[3])
   d.vx=approach(d.vx,0,dt*8)
   d.lane=d.target=laneOf(d.x)
   d.signal=0
   if(!d.recovery&&!d.damage.disabled&&Math.abs(lanes[d.lane]-d.x)>.001){
    d.signal=Math.sign(lanes[d.lane]-d.x);d.delay=0
   }
  }else d.v=approach(d.v,clamp(d.v+d.a*dt,0,36),dt*9)
  d.z-=d.v*dt
  if(d.signal&&d.delay<=0){
   const dx=lanes[d.target]-d.x
   const yielding=d.yielding>0
   const acceleration=yielding?7.3:5.4
   const desired=d.signal*Math.min(yielding?3.95:3.1,Math.sqrt(2*acceleration*Math.abs(dx)))
   d.vx=approach(d.vx,desired,dt*acceleration)
   d.x+=d.vx*dt
   if((lanes[d.target]-d.x)*d.signal<=0){
    d.lane=d.target;d.x=lanes[d.lane];d.vx=0;d.signal=0;d.cooldown=3
   }
  }
  if(!d.passed&&d.z-c.z>5&&d.z-c.z<6&&-c.vz>d.v+1){
   d.passed=true;t.passes++
  }
  contact(c,d,impact)
 }
 // A struck vehicle can be pushed into the next car in the queue.
 for(let i=0;i<t.vehicles.length;i++){
  const a=t.vehicles[i]
  if(!a.recovery&&!a.damage.disabled)continue
  for(let j=0;j<t.vehicles.length;j++){
   const b=t.vehicles[j]
   if(i===j||j<i&&(b.recovery||b.damage.disabled))continue
   secondary(a,b)
  }
 }
 // The blind-spot warning takes precedence over a driver's willingness
 // to yield. A turn indicator is not a guarantee of an open lane.
 t.blocked=!!t.signal&&(t.to<0||t.to>3||t.vehicles.some(d=>{
  if(!occupies(d,t.to))return false
  const gap=c.z-d.z
  return Math.abs(gap)<9+Math.max(0,gap>0?-c.vz-d.v:d.v+c.vz)*1.8
 }))
 if(t.openSides)return
 const half=1.02+Math.abs(Math.sin(c.yaw))*c.spec.wheelbase*.5
 if(c.x<edges[0]+half)impact(c,-1,0,edges[0]+half-c.x)
 if(c.x>edges[1]-half)impact(c,1,0,c.x-edges[1]+half)
}
