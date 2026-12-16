import {reset,specs,step} from '../src/physics.js'
import {dynamics} from '../src/dynamics.js'

const dt=1/120

export function acceleration(spec){
 const c=reset({},spec,0,'yard')
 const times=[]
 // Use an unbounded, level strip to avoid hitting a map barrier.
 for(let tick=1;tick<=20/dt&&times.length<2;tick++){
  dynamics(c,{gas:1},dt,1,{x:0,z:0})
  if(-c.vz*3.6>=(times.length+1)*100)times.push(tick*dt)
 }
 return times
}

export function braking(spec,map){
 const c=reset({},spec,0,map)
 c.vz=-100/3.6
 const start=c.z
 for(let i=0;i<6/dt;i++){
  step(c,{brake:true},dt)
  if(!c.speed)return start-c.z
 }
 throw Error(spec.name+' did not stop')
}

if(import.meta.filename===process.argv[1]){
 console.table(specs.map(s=>{
  const [t1,t2]=acceleration(s)
  return {car:s.name,'0–100 s':t1.toFixed(2),'0–200 s':t2.toFixed(2),
   '100–0 dry m':braking(s,'yard').toFixed(2),'100–0 damp m':braking(s,'city').toFixed(2)}
 }))
}
