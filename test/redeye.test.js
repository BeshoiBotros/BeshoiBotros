import test from 'node:test'
import assert from 'node:assert/strict'
import {specs,reset,step} from '../src/physics.js'
import {dynamics} from '../src/dynamics.js'
import {powerLabel,torqueAt} from '../src/vehicles.js'

const car=specs.find(s=>s.model==='SRT'),dt=1/120
test('Redeye uses SAE horsepower, the high-output V8 and the standard axle',()=>{
 assert.equal(powerLabel(car),'797 HP')
 assert.equal(torqueAt(car,4500),959)
 assert.equal(Math.round(torqueAt(car,6300)*6300*Math.PI/30/745.699872),797)
 assert.equal(car.drive,'RWD')
 assert.equal(car.mass,2123)
 assert.equal(car.final,2.62)
 assert.equal(car.gears.length,9)
})
test('dry straight Redeye run with automatic shifts and stability control',()=>{
 const c=reset({},car,0,'yard'),z=c.z
 let sixty,hundred,quarter
 for(let i=1;i<=120*15;i++){
  dynamics(c,{gas:1},dt,1,{x:0,z:0})
  if(-c.vz>=60*.44704)sixty??=i*dt
  if(-c.vz>=100/3.6)hundred??=i*dt
  if(z-c.z>=402.336)quarter??=i*dt
 }
 assert.ok(sixty>3.8&&sixty<4.2)
 assert.ok(hundred>4&&hundred<4.4)
 assert.ok(quarter>11.6&&quarter<12.5)
})
test('Redeye ABS stops from 70 mph in about 47 metres on dry pavement',()=>{
 const c=reset({},car,0,'yard'),z=c.z
 c.vz=-70*.44704
 for(let i=0;i<600;i++)step(c,{brake:1},dt)
 assert.ok(Math.abs(c.vz)<.1)
 assert.ok(z-c.z>44&&z-c.z<50)
})
