import {clamp} from './vehicles.js'

// Independent centres let a driver hold partial throttle and make small
// corrections without crossing directly from throttle into braking.
export function dragInput(dx,dy,radius){
 const axis=(delta,zone)=>Math.sign(delta)*clamp((Math.abs(delta)/radius-zone)/(1-zone),0,1)
 const pedal=axis(-dy,.13)
 return {steer:axis(dx,.067),gas:Math.max(0,pedal),brake:Math.max(0,-pedal)}
}

export function driverPad(canvas,pad,enabled){
 let pointer=null,originX,originY,radius,axes
 function clear(){
  pointer=null;axes=null;pad.hidden=true
 }
 clear()
 canvas.addEventListener('pointerdown',e=>{
  if(!enabled()||e.button!==0||pointer!==null)return
  canvas.setPointerCapture(e.pointerId)
  pointer=e.pointerId
  originX=e.clientX;originY=e.clientY
  radius=clamp(Math.min(innerWidth,innerHeight)*.21,62,128)
  axes=dragInput(0,0,radius)
  pad.style.left=originX+'px';pad.style.top=originY+'px'
  pad.style.width=pad.style.height=2*radius+'px'
  pad.style.setProperty('--x','0px');pad.style.setProperty('--y','0px')
  pad.style.setProperty('--pedal','#fff')
  pad.hidden=false
 })
 canvas.addEventListener('pointermove',e=>{
  if(e.pointerId!==pointer)return
  axes=dragInput(e.clientX-originX,e.clientY-originY,radius)
  pad.style.setProperty('--x',radius*axes.steer+'px')
  pad.style.setProperty('--y',radius*(axes.brake-axes.gas)+'px')
  pad.style.setProperty('--pedal',axes.gas?'#ceff36':axes.brake?'#ff5d46':'#fff')
 })
 for(const key of ['pointerup','pointercancel','lostpointercapture']){
  canvas.addEventListener(key,e=>{if(e.pointerId===pointer)clear()})
 }
 return {read:()=>axes,clear}
}
