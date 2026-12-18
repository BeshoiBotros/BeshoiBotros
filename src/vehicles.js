// SI units. PS is metric horsepower. See PHYSICS.md for data and estimates.
// Estimated chassis response. Roll and pitch gradients in rad/(m/s²),
// natural frequencies in Hz and tyre relaxation lengths in metres.
const base={
  rollGain:.0052,pitchGain:.0036,rollHz:1.96,pitchHz:1.73,damping:.69,relax:.33,steeringRatio:14,
  wheelbase:2.76,track:[1.61,1.6],front:.52,cg:.515,inertiaRadius:1.27,
  tyreRadius:.334,turning:11.9,cdA:.76,final:3.154,redline:7400,cylinders:6,
  muX:1.22,muY:1.12,efficiency:.90,top:250,
  gears:[3.478,5,3.2,2.143,1.72,1.313,1,.823,.64]
}
export const specs=[
 {name:'KAIRO GT',power:485,weight:1430,drive:'RWD',color:0xff2607,torque:598,band:[3000,5700],front:.51,muX:1.19},
 {name:'STRADA V8',power:590,weight:1580,drive:'RWD',color:0xffad08,torque:715,band:[2400,5600],cylinders:8,front:.54,muX:1.17,muY:1.07},
 {name:'NEBULA RS',power:420,weight:1310,drive:'AWD',color:0x287eff,torque:532,band:[2700,5500],front:.56,muX:1.12,muY:1.1},
 {name:'M4 COMPETITION',model:'G82',size:[4.794,1.887,1.393],power:510,weight:1725,drive:'RWD',color:0xdfe8fa,torque:650,band:[2750,5500],
  rollGain:.0044,pitchGain:.0032,rollHz:2.23,pitchHz:1.93,relax:.31,steeringRatio:14.6,
  wheelbase:2.857,track:[1.617,1.605],front:.528,cg:.51,inertiaRadius:1.295,turning:12.2,cdA:.34*2.29,
  tyreRadius:.333,redline:7200,muX:1.4,muY:1.13},
 {name:'M5 COMPETITION',model:'F90',size:[4.983,1.903,1.469],power:625,weight:1895,drive:'AWD',color:0x1e57ad,torque:750,band:[1800,5860],
  rollGain:.005,pitchGain:.0037,rollHz:1.94,pitchHz:1.72,relax:.34,steeringRatio:14.3,
  wheelbase:2.982,track:[1.625,1.594],front:.543,cg:.54,inertiaRadius:1.39,turning:12.6,cdA:.77,
  tyreRadius:.346,redline:7200,cylinders:8,efficiency:.835,muX:1.205,muY:1.09},
 {name:'HELLCAT REDEYE',model:'SRT',make:'Dodge',size:[5.017,1.989,1.461],power:797*745.699872/735.499,hp:797,
  drive:'RWD',color:0xc60a11,weight:2048,torque:959,band:[4500,4500],redline:6500,cylinders:8,
  rollGain:.0059,pitchGain:.0041,rollHz:1.79,pitchHz:1.59,damping:.64,relax:.36,steeringRatio:16,
  wheelbase:2.951,track:[1.666,1.657],front:.567,cg:.538,inertiaRadius:1.401,turning:11.8,cdA:.868,
  tyreRadius:.349,efficiency:.79,muX:1.38,muY:1.065,brakeGrip:1.115,top:326.7,final:2.62,
  gears:[3.30,4.71,3.14,2.10,1.67,1.29,1,.84,.67],
  // Interpolate the supercharged V8 curve around the published peaks.
  curve:[[800,490],[1600,673],[2400,783],[3400,875],[4500,959],[5400,941],[6300,901],[6600,843]]},
 {name:'FALCON X1',model:'X1',aero:true,size:[5.04,2.16,1.24],power:850,weight:1620,drive:'AWD',color:0xff950b,
  torque:970,band:[2300,6000],front:.49,wheelbase:2.86,track:[1.78,1.78],tyreRadius:.36,final:3.44,
  cdA:.48,top:1000,cg:.37,muX:1.23,muY:1.14,pitchGain:.0027,rollGain:.0036,
  gears:[3.48,5,3.2,2.143,1.55,1.03,.69,.45,.274]}
].map(profile=>{
 const s={...base,...profile}
 s.mass=s.weight+75
 s.inertia=s.mass*s.inertiaRadius**2
 const turnRadius=Math.sqrt((s.turning/2-.135)**2-s.wheelbase**2)-s.track[0]/2
 s.lock=Math.atan(s.wheelbase/turnRadius)
 return s
})
export const clamp=(x,a,b)=>Math.max(a,Math.min(b,x))
export const approach=(a,b,step)=>a+clamp(b-a,-step,step)

export const powerLabel=s=>s.hp?s.hp+' HP':s.power+' PS'

export function torqueAt(s,rpm){
 if(s.curve){
  let i=1
  while(i<s.curve.length-1&&rpm>s.curve[i][0])i++
  const [a,t]=s.curve[i-1],[b,u]=s.curve[i]
  return Math.min(t+(u-t)*clamp((rpm-a)/(b-a),0,1),s.hp*745.699872*30/(Math.PI*Math.max(800,rpm)))
 }
 const [start,end]=s.band
 const fill=.49+.51*clamp((rpm-800)/(start-800),0,1)
 const drop=1-.13*clamp((rpm-Math.max(end,6300))/(s.redline-6300),0,1)**2
 return Math.min(s.torque*fill,s.power*735.499*30/(Math.PI*Math.max(800,rpm)))*drop
}

// Commands arrive on button edges. Apply the latest target once, at the
// next available physics tick, including when a previous shift is finishing.
export function shiftGear(c,command){
 if(command==='toggle'){
  c.manual=!(c.manual||c.requestedGear)
  c.requestedGear=0
  c.gearWarning=0
  return
 }
 if(c.reverse||c.gear<1)return
 const current=c.requestedGear||c.gear
 const target=command==='down'?current-1:command==='up'?current+1:command
 if(!Number.isInteger(target)||target<1||target>=c.spec.gears.length)return
 c.requestedGear=target
 c.gearWarning=0
}

export function transmission(c,v,dt){
 const s=c.spec,reverse=c.reverse
 const rear=(c.tyres[2].spin+c.tyres[3].spin)/2
 const front=(c.tyres[0].spin+c.tyres[1].spin)/2
 const shaft=Math.abs(rear*(1-c.split)+front*c.split)
 const roadRPM=Math.abs(v)/s.tyreRadius*s.final*30/Math.PI
 const rpmPerRatio=shaft*s.final*30/Math.PI
 let gear=reverse?-1:Math.max(c.gear,1)
 c.shift=Math.max(0,c.shift-dt)
 c.shiftLock=Math.max(0,c.shiftLock-dt)
 c.gearWarning=Math.max(0,c.gearWarning-dt)
 if(reverse){
  c.requestedGear=0
  c.gearWarning=0
 }else if(c.requestedGear&&c.shift===0){
  const target=c.requestedGear
  c.requestedGear=0
  // Check both road speed and driveline speed. Locked or spinning tyres
  // can otherwise make a downshift appear safe. Never retry it later.
  const maxRPM=s.redline/s.gears[target]
  if(target<gear&&Math.max(roadRPM,rpmPerRatio)>maxRPM){
   c.gearLimit=roadRPM>maxRPM?Math.floor(maxRPM*Math.PI*s.tyreRadius*3.6/(30*s.final)):0
   c.gearWarning=1.8
  }else{
   c.manual=true
   gear=target
  }
 }else if(!c.manual&&c.shiftLock===0){
  const up=2550+(s.redline-2760)*c.throttle
  const down=1210+2050*c.throttle
  if(c.throttle>.08&&gear<8&&Math.min(roadRPM*1.105,rpmPerRatio)*s.gears[gear]>up)gear++
  else if(gear>1&&roadRPM*s.gears[gear]<down&&roadRPM*s.gears[gear-1]<up*.93)gear--
 }
 if(gear!==c.gear){
  c.shift=gear*c.gear>0?.108:0
  c.shiftLock=.28
  c.gear=gear
 }
 const ratio=s.gears[gear<0?0:gear]
 const coupled=ratio*rpmPerRatio
 const launch=850+Math.min(1,c.throttle*1.6)*(gear===1?2150:950)
 const rpm=clamp(Math.max(launch,coupled),850,s.redline+80)
 c.rpm+=(rpm-c.rpm)*(1-Math.exp(-dt*22))
 const cut=1-.59*Math.sin(c.shift/.108*Math.PI)
 const limiter=clamp((s.redline+150-coupled)/260,0,1)*clamp(((reverse?46:s.top)-Math.abs(v)*3.6)/3,0,1)
 // Launch torque management on the heavier AWD saloon.
 const launchMap=s.model==='F90'&&gear===1?.7+.30*clamp(Math.abs(v)/14,0,1):1
 const engine=torqueAt(s,c.rpm)*c.throttle*cut*limiter*launchMap
 const coast=(1-c.throttle)*clamp((coupled-1050)/1050,0,1)*(12+c.rpm*.005)
 // Ease the clutch back in during a manual shift as the revs match.
 const engagement=c.manual?1-(c.shift/.108)**2:1
 return (engine-coast)*engagement*ratio*s.final*s.efficiency*(reverse?-1:1)
}
