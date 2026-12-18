import * as T from 'three'
import {V,mat,strip,mesh,batch,canvas} from './geometry.js'

// Continuous wheel arches and a single tinted bubble canopy. Flight surfaces
// live outside the static body batch so each can extend about its own hinge.
export function falcon({root,body,paint,carbon,trim,glass,steel,led,box,line}){
 const ice=new T.MeshBasicMaterial({color:0x81fcff,toneMapped:false,side:T.DoubleSide})
 const alloy=mat(0x303a49,.81,.22)
 const dark=mat(0x080d19,.55,.17)
 const wings=[],fins=[],plumes=[],vortices=[]
 const vapor=canvas(128,256,g=>{
  const grad=g.createLinearGradient(0,0,0,256)
  grad.addColorStop(0,'#d7ffff00');grad.addColorStop(.29,'#eeffff9a');grad.addColorStop(1,'#dffaff00')
  g.fillStyle=grad;g.fillRect(0,0,128,256);g.globalCompositeOperation='destination-in'
  const across=g.createLinearGradient(0,0,128,0)
  across.addColorStop(0,'#ffffff00');across.addColorStop(.5,'#ffffffff');across.addColorStop(1,'#ffffff00')
  g.fillStyle=across;g.fillRect(0,0,128,256)
 })
 const mark=canvas(512,96,g=>{
  g.textAlign='center';g.font='italic 900 73px Arial';g.fillStyle='#fcfaff';g.fillText('F A L C O N',256,76)
 })
 mesh(body,new T.PlaneGeometry(.71,.126),new T.MeshBasicMaterial({map:mark,transparent:true}),0,.665,2.51)
 for(const sign of [-1,1]){
  const w=x=>x*sign
  const skin=[],glasshouse=[],spine=[],lip=[],rim=[]
  for(let i=0;i<=176;i++){
   const z=-2.47+4.94*i/176
   const arch=Math.abs(Math.abs(z)-1.43)
   const a=Math.exp(-((arch/.63)**2))
   const deck=.62+.049*z+.031*Math.cos(1.9*z)-.19*Math.max(0,-z-1.86)
   const h=.73+.047*z+.162*a-.35*Math.max(0,-z-1.76)
   const b=arch<.406?.358+Math.sqrt(.406**2-arch**2):.139
   const span=1.004+.083*a-.28*Math.max(0,-z-1.93)-.11*Math.max(0,z-2.11)
   const p=(x,y)=>[w(x),y,z]
   skin.push([p(0,deck),p(.44,deck+.012),p(span*.74,h-.065),p(span*.9,h),p(span,h-.052),
    p(span*1.007,Math.max(b+.015,h-.114)),p(span*.984,b),p(.69,b)])
   lip.push(p(.888*span,h+.003))
   if(z> -1.69&&z<1.84){
    const f=Math.sin(Math.PI*(z+1.69)/3.53),s=.72*f**.39
    const cap=deck+.604*f**1.5
    glasshouse.push([p(0,cap),p(.55*s,cap-.045*f),p(.83*s,cap-.14*f),p(s,deck+.014),p(s,.49)])
    spine.push(p(.14*s,cap+.002))
    rim.push(p(.855*s,cap-.14*f))
   }
  }
  strip(body,skin,paint);strip(body,glasshouse,glass)
  line(carbon,.014,rim);line(alloy,.009,spine)
  line(trim,.009,lip)
  for(const z of [-1.43,1.43]){
   const tube=mesh(body,new T.CylinderGeometry(.398,.398,.19,40),trim,w(.738),.36,z)
   tube.rotation.z=Math.PI/2
  }
  // Intake tunnels, splitter and LED signatures
  strip(body,[[[w(.99),.169,-.78],[w(1.01),.2,.945]],[[w(1.016),.32,-.47],[w(1.052),.69,.96]]],dark)
  for(let i=0;i<4;i++)box(alloy,w(1.054),.33+i*.033,.64+i*.068,.025,.22,.041,.005).rotation.x=.41
  line(ice,.013,[[w(.99),.189,-.94],[w(1.047),.17,.47],[w(1.065),.263,.91]])
  line(paint,.038,[[w(.89),.7,-.87],[w(.95),.59,-.4],[w(1.046),.19,.56],[w(1.071),.19,.94]])
  box(carbon,w(.971),.123,0,.18,.074,2.13,.021)
  const lamps=[[w(.28),.379,-2.512],[w(.795),.408,-2.509],[w(.953),.56,-2.11],[w(.99),.641,-1.99]]
  line(dark,.061,lamps);line(ice,.021,lamps.map(([x,y,z])=>[x+w(.012),y+.029,z-.054]))
  line(led,.026,[[0,.811,2.52],[w(.57),.832,2.514],[w(.96),.797,2.505],[w(.98),.753,2.18]])
  line(led,.011,[[w(.26),.758,2.524],[w(.82),.75,2.524],[w(.926),.717,2.522]])
  for(let i=0;i<6;i++)box(carbon,w(.437),.801-i*.008,1.56+i*.105,.465,.03,.056,.009).rotation.x=.13
  const x=w(.619)
  for(const [r,z,m] of [[.245,2.51,alloy],[.213,2.522,trim],[.182,2.529,ice],[.15,2.538,dark],[.063,2.55,ice]]){
   mesh(body,new T.CircleGeometry(r,12),m,x,.418,z)
  }
  for(let k=0;k<12;k++){
   const a=k*Math.PI/6
   box(steel,x+.111*Math.cos(a),.418+.111*Math.sin(a),2.545,.088,.012,.01,0).rotation.z=a+.49
  }
  const jet=new T.Group();root.add(jet);jet.position.set(x,.418,2.56)
  for(const [r,l,color,opacity] of [[.176,1.4,0x00abff,.43],[.12,.84,0xaeffff,.8]]){
   const m=new T.MeshBasicMaterial({color,transparent:true,opacity,depthWrite:false,blending:T.AdditiveBlending})
   mesh(jet,new T.ConeGeometry(r,l,20),m,0,0,l/2).rotation.x=Math.PI/2
  }
  plumes.push(jet)
  const mist=new T.MeshBasicMaterial({map:vapor,transparent:true,blending:T.AdditiveBlending,depthWrite:false})
  const trail=mesh(root,new T.PlaneGeometry(.18,7.6),mist,w(4.31),.99,5.7)
  trail.rotation.x=-Math.PI/2
  vortices.push(trail)
  const wing=new T.Group();root.add(wing);wing.position.set(w(.74),.675,-.62)
  function blade(g,points,material){
   strip(g,points.map(([x,y,z,d])=>[[w(x),y,z],[w(x),y+.074,z+d*.16],[w(x),y+.03,z+d*.83],[w(x),y,z+d]]),material)
  }
  blade(wing,[[0,0,0,2.36],[.85,.014,.42,1.88],[3.3,.127,2.04,.69],[3.61,.28,2.29,.42]],paint)
  blade(wing,[[.5,.083,.44,.19],[3.29,.192,2.16,.15],[3.57,.34,2.38,.09]],carbon)
  blade(wing,[[.42,.062,1.89,.51],[3.21,.18,2.57,.19],[3.6,.317,2.6,.116]],alloy)
  blade(wing,[[.51,.1,.51,.041],[3.25,.242,2.17,.038],[3.5,.38,2.39,.033]],ice)
  box(ice,w(3.58),.326,2.51,.085,.076,.47,.025,wing)
  batch(wing);wings.push(wing)
  const fin=new T.Group();root.add(fin);fin.position.set(w(.77),.803,1.17)
  blade(fin,[[0,0,0,1.15],[.36,.72,.76,.63],[.54,1.12,1.11,.37]],carbon)
  blade(fin,[[.05,.05,.26,.22],[.41,.79,.97,.14],[.55,1.12,1.32,.1]],paint)
  batch(fin);fins.push(fin)
 }
 box(carbon,0,.14,-2.25,1.91,.096,.66,.045)
 box(trim,0,.29,-2.462,1.73,.298,.089,.039)
 box(paint,0,.376,-2.464,.7,.096,.131,.035)
 box(trim,0,.44,2.43,1.92,.653,.151,.044)
 box(paint,0,.8,2.438,1.93,.106,.123,.04)
 box(carbon,0,.146,2.365,2.01,.122,.422,.035)
 for(let i=-2;i<=2;i++)box(alloy,i*.125,.243,2.49,.032,.21,.267,.006).rotation.x=.27
 for(const x of [-.713,.713])box(carbon,x,.903,2.125,.064,.313,.2,.018).rotation.x=.34
 box(carbon,0,1.051,2.216,2.13,.066,.28,.024).rotation.x=-.115
 box(led,0,1.058,2.358,1.99,.017,.008,0)
 return (c,time,wheels)=>{
  const k=c.flight?.pose.deploy??0
  for(const o of wings){o.visible=k>.002;o.scale.x=Math.max(.001,k);o.position.y=.61+.1*k}
  for(const o of fins){o.scale.y=.11+.89*k;o.visible=k>.002}
  for(const {hub} of wheels){
   hub.visible=k<.99
   hub.scale.setScalar(1-.96*k)
   hub.position.y=.36+.118*k
  }
  for(const o of root.children)if(o.isMesh&&o.material.transparent&&!vortices.includes(o))o.visible=c.y<.2||!c.flight
  const throttle=c.flight?.pose.speed/343||(!c.flight?Math.max(0,(c.speed-32)/81)*c.throttle:0)
  for(const trail of vortices){
   trail.visible=k>.99&&c.speed>250
   trail.material.opacity=Math.max(0,(c.speed-250)/100)*(.72+.06*Math.sin(time*20))
  }
  for(const jet of plumes){
   jet.visible=throttle>.02
   jet.scale.z=Math.min(1.4,throttle)*(.89+.1*Math.sin(time*63))
  }
 }
}
