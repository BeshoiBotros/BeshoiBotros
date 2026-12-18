import {stops} from './atlas.js'
import {planFlight,SONIC} from './flight.js'
const $=id=>document.getElementById(id)
const duration=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0')
const km=d=>(d/1000).toFixed(d<1000?2:1)
export function planner(launch,back){
 const panel=$('planner'),select=$('destination'),map=$('landingMap'),ctx=map.getContext('2d')
 for(const [id,[name]] of stops.entries())select.add(new Option(name,id))
 select.add(new Option('نقطة على الخريطة','pin'))
 select.lastChild.disabled=true
 let atlas,source,end,flight,scale
 function preview(){
  const name=select.selectedOptions[0].textContent
  flight=planFlight(source,end,name)
  $('launch').disabled=!flight
  $('flightInfo').textContent=flight?km(flight.length)+' كم  ·  '+duration(Math.ceil(flight.duration))+'  ·  '+Math.round(flight.peak*3.6)+' كم/س كحد أقصى':'اختار وجهة أبعد من ٥٠ متر'
  const {width:w,height:h}=map
  ctx.fillStyle='#122435';ctx.fillRect(0,0,w,h)
  ctx.save();ctx.translate(w/2,h/2);ctx.scale(scale,scale);ctx.translate(-end.x,-end.z)
  const nearby=atlas.nearby(end.x,end.z,w/2/scale+10)
  for(const kind of [3,4,2,1])for(const f of nearby)if(f.kind===kind){
   ctx.beginPath()
   for(const v of f.pts)ctx.lineTo(...v)
   if(kind===1){
    ctx.strokeStyle=f.attr>=32?'#9db6cc':'#557087';ctx.lineWidth=Math.max(2/scale,f.attr/4);ctx.stroke()
   }else{
    ctx.fillStyle=kind===3?'#115581':kind===4?'#244d46':'#283e53';ctx.fill()
   }
  }
  ctx.strokeStyle='#a8d9f6';ctx.lineWidth=3/scale;ctx.setLineDash([9/scale,8/scale])
  ctx.beginPath();ctx.moveTo(source.x,source.z);ctx.lineTo(end.x,end.z);ctx.stroke();ctx.restore()
  for(const [r,color] of [[32,'#ceff3644'],[18,'#ceff36'],[9,'#0d2133']]){
   ctx.fillStyle=color;ctx.beginPath();ctx.arc(w/2,h/2,r,0,Math.PI*2);ctx.fill()
  }
  ctx.fillStyle='white';ctx.font='bold 22px Arial';ctx.fillText('N ↑',w-66,39)
  ctx.fillText(Math.round(120/scale)+' m',24,h-28);ctx.fillRect(24,h-19,120,4)
 }
 function pick(){
  end=atlas.spawn(+select.value)
  scale=.86;preview()
 }
 select.onchange=pick
 map.onclick=e=>{
  const rect=map.getBoundingClientRect()
  const x=end.x+((e.clientX-rect.left)/rect.width-.5)*map.width/scale
  const z=end.z+((e.clientY-rect.top)/rect.height-.5)*map.height/scale
  const road=atlas.road(x,z,atlas.nearby(x,z,220))
  if(road.d>180){$('flightInfo').textContent='مفيش شارع قريب هنا. اختار نقطة تانية.';flight=null;$('launch').disabled=true;return}
  end=road;select.value='pin';preview()
 }
 $('closer').onclick=()=>{scale=Math.min(4,scale*2);preview()}
 $('farther').onclick=()=>{scale=Math.max(.22,scale/2);preview()}
 $('launch').onclick=()=>{if(flight){panel.close();launch(flight)}}
 $('cancelFlight').onclick=()=>{panel.close();back()}
 panel.oncancel=e=>{e.preventDefault();$('cancelFlight').click()}
 return (a,c)=>{
  atlas=a;source=c
  select.value=Math.hypot(c.x,c.z)<3000?'7':'0'
  pick();panel.showModal()
 }
}
export function airHud(c){
 const {name,length,pose:p,rate}=c.flight
 $('to').textContent=name
 $('phase').textContent=p.phase+'  ·  '+km(length-p.dist)+' كم متبقي'
 $('travelled').style.width=100*p.dist/length+'%'
 $('eta').textContent='الوصول خلال '+duration(Math.ceil(p.remaining/rate))
 $('mach').textContent='M '+(c.speed/SONIC).toFixed(2)
 $('height').textContent=Math.round(c.speed*3.6)+' KM/H   •   '+Math.round(p.y)+' M'
 $('fast').textContent=rate+'×'
}
