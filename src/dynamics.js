import {approach,clamp,transmission} from './vehicles.js'

const G=9.81
const wheelInertia=1.63
export function newTyres(){
 return [-1,1,-1,1].map((side,i)=>({side,front:i<2,spin:0,rotation:0,angle:0,load:0,kappa:0,slip:0,deflection:0,fx:0,fy:0,usage:0}))
}

// At high speed hold a smaller steering angle after the initial turn-in.
// This reduces excess slip and leaves front tyre grip for the return stroke.
function roadTrim(c,speed,quick){
 return 1-quick*clamp(Math.abs(c.lat)/9,0,1)*(c.mode==='road'?.32:.16)*clamp((speed-18)/20,0,1)
}

function controls(c,u,v,w,dt){
 const speed=Math.hypot(v,w),s=c.spec
 const gas=clamp(Number(u.gas||0),0,1),brake=clamp(Number(u.brake||0),0,1)
 // Reverse requires a separate pedal press at rest.
 if(!brake)c.brakeHold=false
 if(brake&&!c.reverse&&(speed>.12||gas||c.throttle>.01))c.brakeHold=true
 if(brake&&!c.brakeHold&&speed<.12&&!gas)c.reverse=true
 if(!brake&&c.reverse&&(speed<.12||gas&&speed<.4))c.reverse=false
 const stopping=c.brakeHold||c.reverse&&gas>0
 const requested=stopping?0:c.reverse?brake*.52:gas
 c.throttle=approach(c.throttle,requested,dt*(stopping?22:requested>c.throttle?5.4:8))
 c.brake=approach(c.brake,stopping?(c.reverse?gas:brake):0,dt*(stopping?11:15))
 c.hand=approach(c.hand,u.hand&&!stopping?1:0,dt*(stopping?28:u.hand?14:8))
 if(c.hand>.01)c.driftTime=.68
 else c.driftTime=Math.max(0,c.driftTime-dt)
 const steer=clamp(u.steer||0,-1,1)
 const returning=steer*c.steer<=0||Math.abs(steer)<Math.abs(c.steer)
 // Shorter input ramp on the highway. Keep the tyre limits and the
 // physical steering rack, including when changing direction mid-turn.
 const quick=c.traffic||c.trip?clamp((speed-5)/10,0,1):0
 const release=steer*c.steer<0?5.4:5.2
 c.steer=approach(c.steer,steer,dt*(returning?release+quick*5:2.95+quick*6.45))
 // A gamepad can request partial lock. Shape keyboard strokes and reserve
 // extra steering travel to countersteer beyond the normal cornering range.
 const beta=Math.atan2(w,Math.max(3,Math.abs(v)))
 const rearSlip=Math.atan2(w-s.wheelbase*s.front*c.omega,Math.max(3,Math.abs(v)))
 const scale=Math.min(s.lock,Math.atan(s.wheelbase*G*1.15/(v*v+22))+.068+.085*clamp((7-speed)/4,0,1))
 const counter=c.steer*rearSlip>0?Math.min(.45,Math.abs(rearSlip)*1.14):0
 // Progressively reduce centre sensitivity at speed. Retain the full
 // angle for a deliberate turn and for catching a rear slide.
 const slide=clamp((Math.abs(rearSlip)-.045)/.21,0,1)
 const precision=clamp((speed-18)/24,0,1)*(1-slide)
 const curvature=.45-.23*quick+.48*precision
 const shaped=c.steer*(1-curvature*(1-Math.abs(c.steer)))
 const trim=roadTrim(c,speed,quick)
 const user=shaped*(scale*trim+counter)*(s.aero?Math.min(1,(61/Math.max(1,speed))**1.65):1)
 const stabilizing=c.mode!=='off'&&v>4
 const road=c.mode==='road'
 // Steering assist acts at the rack only. Feed back rear slip, not the
 // centre-of-mass angle caused by rotating normally around a tight corner.
 // At motorway speed, damp excess yaw as the rear tyres approach
 // saturation. Only road mode can add this rack correction.
 const yawLimit=G/Math.max(3,speed)
 const excess=c.omega-clamp(c.omega,-yawLimit,yawLimit)
 const damping=road?clamp((speed-29)/19,0,1)*clamp((Math.abs(rearSlip)-.06)/.045,0,1)*.052*excess:0
 const feedback=stabilizing?clamp(rearSlip*(road?1.08:.91)*(1+.4*c.brake)*slide-c.omega*(road?.053:.029)-damping,-.51,.51):0
 const goal=clamp(user+feedback,-s.lock,s.lock)
 c.rack=approach(c.rack,goal,dt*(1.56+Math.min(1,Math.abs(beta)*2)))
 c.split=s.drive==='RWD'?0:clamp(.24+.17*c.throttle-.10*Math.min(1,speed/40)+.65*Math.abs(beta),.2,.48)
}

// Sprung body response around the roll and pitch axes. The damper
// reacts to body velocity, so unloading can continue after pedal release.
function springRate(angle,rate,target,hz,damping,dt){
 const w=2*Math.PI*hz
 return rate+dt*(w*w*(target-angle)-2*damping*w*rate)
}

function tyreCurve(u){
 // Smooth peak and gradual falloff toward sliding friction.
 return Math.sin(1.55*Math.atan(1.06*u))
}

export function dynamics(c,u,dt,surface,slope){
 const {spec:s,tyres:wheels}=c
 const sin=Math.sin(c.yaw),cos=Math.cos(c.yaw)
 const v=c.vx*sin-c.vz*cos,w=c.vx*cos+c.vz*sin
 const speed=Math.hypot(v,w)
 if(!c.initialized){
  for(const t of wheels)t.spin=v/s.tyreRadius
  // A rolling test start must have a feasible gear before the first tick.
  if(v>0){
   const shaftRPM=v/s.tyreRadius*s.final*30/Math.PI
   while(c.gear<8&&shaftRPM*s.gears[c.gear]>s.redline-210)c.gear++
   c.rpm=Math.max(c.rpm,shaftRPM*s.gears[c.gear])
  }
  c.initialized=true
 }
 controls(c,u,v,w,dt)
 const torque=transmission(c,v,dt)
 const mass=s.mass,L=s.wheelbase,r=s.tyreRadius
 // Fast geometric load transfer plus the delayed contribution of
 // the springs and anti-roll bars. Each axle keeps its total load.
 const longitudinal=.72*c.load+.28*c.pitch/s.pitchGain
 const frontLoad=clamp(s.front*mass*G-mass*longitudinal*s.cg/L,.18*mass*G,.84*mass*G)
 const yawTarget=v*Math.tan(c.rack)/L
 const yawError=c.omega-clamp(yawTarget,-G/Math.max(2,speed),G/Math.max(2,speed))
 const sport=c.mode==='sport'
 const esc=c.mode!=='off'&&v>3
 const rearSlip=Math.atan2(w-L*s.front*c.omega,Math.max(3,Math.abs(v)))
 const risk=Math.abs(rearSlip)+.13*Math.max(0,Math.abs(yawError)-.22)
 const threshold=c.brake>.05?.085:sport?.315:c.driftTime>0?.219:.122
 const correction=esc?clamp((risk-threshold)*4.6,0,1):0
 const rearPressure=c.hand*(esc?clamp(1-(risk-threshold)*9,0,1):1)
 const transfer=mass*s.cg*(.72*c.lat+.28*c.roll/s.rollGain)
 let totalX=0,totalY=0,moment=0,slide=0
 c.abs=false;c.tc=false;c.esc=correction>.05
 // A clutch-type locking differential resists left/right speed differences.
 const frontLock=clamp((wheels[1].spin-wheels[0].spin)*8,-90,90)
 const rearLock=clamp((wheels[3].spin-wheels[2].spin)*32,-510,510)
 for(const t of wheels){
  const front=t.front,side=t.side
  const arm=front?L*(1-s.front):-L*s.front
  const track=s.track[front?0:1],offset=side*track*.5
  const axleLoad=front?frontLoad:mass*G-frontLoad
  const load=clamp(axleLoad*.5-side*transfer*(front?.56:.44)/track,axleLoad*.035,axleLoad*.965)
  t.load=load
  const mu=surface*clamp(1-.105*(load/(mass*G*.25)-1),.82,1.11)
  const capX=load*s.muX*mu,capY=load*s.muY*mu
  t.angle=front?Math.atan2(Math.tan(c.rack)*L,L-offset*Math.tan(c.rack)):0
  const ca=Math.cos(t.angle),sa=Math.sin(t.angle)
  const forward=v-c.omega*offset,lateral=w+c.omega*arm
  const along=ca*forward+sa*lateral,cross=ca*lateral-sa*forward
  const divisor=Math.max(3.6,Math.abs(along))
  // The contact patch develops force over a rolling distance. Use
  // a bounded low-speed time constant at parking speed and on lock-up.
  const geometric=-cross/divisor
  const length=s.relax*clamp(1-Math.abs(geometric)*2,.2,1)*(front?1:.94)*clamp(Math.sqrt(load/(mass*G*.25)),.7,1.22)
  const response=1-Math.exp(-dt*Math.max(9,Math.abs(along))/length)
  t.deflection+=(clamp(geometric,-2,2)-t.deflection)*response
  const slip=t.deflection
  t.slip=Math.atan(geometric)
  let drive=torque*(front?c.split:1-c.split)*.5
  // Disengage the driveline while the simulated rear handbrake locks.
  drive*=1-rearPressure
  let demand=c.brake*(.6+.4*c.brake)*mass*G*(front?.49:.255)
  if(front&&side===Math.sign(rearSlip))demand+=correction*capX*.85
  if(!front&&c.brake)demand*=1-correction*.62
  const hand=front?0:rearPressure
  const lsd=-(front?frontLock:rearLock)*side
  const friction=capX*r
  const gripReserve=Math.sqrt(Math.max(.08,1-Math.min(1,Math.abs(slip)*7)**2))
  if(c.mode!=='off'&&drive>0){
   const allowable=friction*(sport&&Math.abs(c.steer)>.15?1.02:1.001)*Math.max(sport?.56:.19,gripReserve)*(1-correction*.94)
   if(drive>allowable){drive=allowable;c.tc=true}
  }
  // Release more pressure at the rear to preserve lateral grip in trail braking.
  const absLimit=Math.min(capX,load*(s.brakeGrip??1.205)*mu)*Math.max(front?.6:.28,gripReserve)*.985
  if(demand>absLimit)c.abs=true
  const braking=Math.min(demand,absLimit)*r+hand*4300
  // Wheel dynamics run faster than chassis integration to resolve static
  // friction near zero speed without numerical stick/slip oscillations.
  let fx=0,fy=0
  const count=Math.max(2,Math.ceil(dt*capX*r*r*14/(wheelInertia*divisor*1.2)))
  const h=dt/count
  for(let i=0;i<count;i++){
   const kappa=(t.spin*r-along)/divisor
   const sx=12*kappa,sy=(front?9.6:10.4)*slip
   const combined=Math.hypot(sx,sy)
   const factor=combined>1e-6?tyreCurve(combined)/combined:1.643
   const x=capX*sx*factor,y=capY*sy*factor
   fx+=x;fy+=y
   const free=t.spin+(drive+lsd-x*r)*h/wheelInertia
   t.spin=approach(free,0,braking*h/wheelInertia)
   t.kappa=kappa
  }
  fx/=count;fy/=count
  t.rotation+=t.spin*dt
  t.fx=fx;t.fy=fy;t.usage=Math.hypot(fx/capX,fy/capY)
  const x=fx*ca-fy*sa,y=fx*sa+fy*ca
  totalX+=x;totalY+=y;moment+=arm*y-offset*x
  if(!front)slide=Math.max(slide,Math.abs(t.kappa),Math.abs(t.slip))
 }
 const drag=.5*1.225*s.cdA*speed,rolling=mass*G*(surface<.8?.046:.013)/Math.max(speed,.55)
 // X1 turbine thrust is independent of the tyre contact patches. Blend
 // it in above normal road speeds. Reverse thrust assists hard braking.
 const thrust=s.aero&&v>0?clamp((v-32)/26,0,1)*(
  43000*c.throttle**2*(1-c.hand)*(1-c.brake)*clamp((s.top/3.6-v+.55)/.8,0,1)
  -32000*c.brake):0
 const ax=(totalX+thrust-(drag+rolling)*v)/mass
 const ay=(totalY-(drag+rolling)*w)/mass
 const fxWorld=sin*ax+cos*ay-slope.x*G
 const fzWorld=-cos*ax+sin*ay-slope.z*G
 c.vx+=fxWorld*dt;c.vz+=fzWorld*dt
 if(s.aero){
  const ratio=Math.min(1,s.top/3.6/Math.max(1,Math.hypot(c.vx,c.vz)))
  c.vx*=ratio;c.vz*=ratio
 }
 c.omega+=moment/s.inertia*dt
 // Static hold on low gradients, including the automatic hill hold at rest.
 if(Math.hypot(c.vx,c.vz)<.12&&Math.abs(c.omega)<.1&&(!c.throttle||c.brake||c.hand)){
  c.vx=c.vz=c.omega=0
  for(const t of wheels)t.spin=t.deflection=0
 }
 c.yaw+=c.omega*dt
 c.load+=(ax-c.load)*(1-Math.exp(-dt*11));c.lat+=(ay-c.lat)*(1-Math.exp(-dt*14))
 c.rollRate=springRate(c.roll,c.rollRate,ay*s.rollGain,s.rollHz,s.damping,dt)
 c.pitchRate=springRate(c.pitch,c.pitchRate,ax*s.pitchGain,s.pitchHz,s.damping,dt)
 c.roll+=c.rollRate*dt
 c.pitch+=c.pitchRate*dt
 c.slide=clamp((slide-.085)*2.6,0,1)
 c.x+=dt*c.vx;c.z+=dt*c.vz
}
