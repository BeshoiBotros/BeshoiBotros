import {falcon} from './falcon.js'
import * as T from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import {specs} from './physics.js'
import {V,mat,canvas,mesh,strip,batch} from './geometry.js'
export {V,mat,canvas,mesh,strip,batch} from './geometry.js'
import {buildBody} from './bodywork.js'
export function carModel(id){
 const spec=specs[id],root=new T.Group(),body=new T.Group(),wheels=[]
 root.add(body)
 const paint=new T.MeshPhysicalMaterial({color:spec.color,metalness:spec.size?.4:.55,roughness:spec.size?.21:.185,clearcoat:1,clearcoatRoughness:.067,side:T.DoubleSide})
 const carbon=mat(0x111219,.4,.32),rubber=mat(0x111014,.02,.71),trim=mat(0x060509,.2,.5),steel=mat(0x93989f,.9,.19),dark=mat(0x313237,.78,.28)
 const glass=mat(0x1b2733,.6,.085),red=mat(0x730308,.36,.16)
 const led=new T.MeshBasicMaterial({color:0xff1b0a,toneMapped:false}),white=new T.MeshBasicMaterial({color:0xf6fbff})
 const box=(m,x,y,z,w,h,l,r=.012,group=body)=>mesh(group,r?new RoundedBoxGeometry(w,h,l,2,r):new T.BoxGeometry(w,h,l),m,x,y,z)
 const line=(m,r,pts)=>mesh(body,new T.TubeGeometry(new T.CatmullRomCurve3(pts.map(p=>V(...p))),pts.length*4,r,6),m)
 const axle=spec.aero?1.43:1.38,wide=spec.aero?.018:id===1?.035:0
 let transform
 if(spec.aero){
  transform=falcon({root,body,paint,carbon,trim,glass,steel,led,box,line})
 }else if(spec.size){
  buildBody({spec,body,root,wheels,paint,carbon,rubber,trim,steel,dark,glass,red,led,white,box,line})
 }else{
  // Continuous side skins with circular wheel cutouts and flared shoulders.
  const width=z=>.951+wide+.083*Math.exp(-(((Math.abs(z)-axle)/.49)**2))-.114*Math.max(0,Math.abs(z)-1.83)**1.6
  const hood=z=>.835+z*.049-.32*Math.max(-z-1.54,0)**1.6+.043*Math.exp(-(((z-1.63)/.44)**2))
  const ends=z=>z>0?2.28:-2.33
  const fl=z=>.061*Math.exp(-(((Math.abs(z)-axle)/.52)**2))
  for(const side of [-1,1]){
   const rows=[],arches=[[],[]]
   for(let i=0;i<=220;i++){
    let z=-2.33+4.61*i/220,u=Math.abs(z)-axle,w=width(z),h=hood(z),f=fl(z),a=Math.abs(u)
    let b=a<.412?.353+Math.sqrt(.412**2-u*u):.155
    let top=h+f-.037,crease=top-.072
    const v=(x,y)=>[x*side,y,z]
    rows.push([v(0,h+.022),v(w*.52,h+.009),v(w*.7,h-.006),v(w*.81,h+f+.007),v(.903*w,h+f+.003),v(w*.971,top+.02),v(w,top),v(w*1.005,Math.max(crease,b+.01)),v(w*.985,Math.max(b,(crease+b)*.5)),v(w-.035,b+.006),v(w-.11,b)])
    if(a<.412)arches[+(z>0)].push(v(w-.022,b+.006))
   }
   strip(body,rows,paint)
   for(const pts of arches)line(carbon,.011,pts)
   for(const z of [-axle,axle]){
    const arch=mesh(body,new T.CylinderGeometry(.411,.411,.26,48),rubber,.77*side,.352,z)
    arch.rotation.z=Math.PI/2
    arch.scale.x=.97
   }
   // rocker panel, door shut lines and mirrors
   box(carbon,.937*side,.147,0,.128,.099,1.97,.03)
   box(paint,.961*side,.215,-.03,.07,.066,1.92).rotation.x=-.04
   line(trim,.005,[[-.84,.79],[-.86,.53],[-.79,.258],[.47,.258],[.71,.47],[.78,.854]].map(([z,h])=>[(width(z)-.018)*side,h,z]))
   box(dark,side*.966,.736,.491,.025,.034,.213)
   line(carbon,.031,[[side*.85,.88,-.65],[side*.99,.928,-.72],[side*1.098,.975,-.73]])
   box(carbon,side*1.087,.992,-.737,.252,.114,.157,.055).rotation.y=side*.28
   box(paint,side*1.087,1.022,-.75,.25,.073,.148,.03).rotation.y=side*.28
   box(steel,side*1.087,.988,-.664,.192,.074,.014,.006).rotation.y=side*.28
   // flared intakes
   strip(body,[[[side*.961,.279,.31],[side*.968,.294,.883]],[[side*.961,.341,.54],[side*1.007,.643,.994]]],carbon)
   for(let j=0;j<3;j++)box(dark,side*.992,.356+j*.055,.814,.025,.017,.198,0).rotation.y=side*.12
  }
  // Glasshouse sections: z, full height, width at roof, belt height, belt width.
  const lift=id===1?.091:id===2?.053:0
  const cab=[[-1.18,.827,.72,.793,.849],[-1,.936,.68,.804,.873],[-.55,1.178,.628,.812,.88],[-.295,1.264,.626,.821,.88],[-.14,1.292,.633,.83,.883],[.28,1.31,.635,.86,.868],[.54,1.292,.64,.87,.855],[.73,1.245,.657,.88,.85],[1.14,1.106,.692,.915,.84],[1.62,.966,.73,.947,.794]]
  for(const side of [-1,1]){
   const glassRows=[],sideRows=[],rails=[]
   for(let [z,h,w,b,o] of cab){
    h+=lift*Math.max(0,(h-.95)/.36);const p=(x,y)=>[x*side,y,z]
    glassRows.push([p(0,h+.027),p(w*.5,h+.022),p(w*.9,h+.006),p(w,h)])
    rails.push([p(w-.002,h+.003),p(w+.042,h-.008),p(w+.057,h-.029)])
    sideRows.push([p(w+.054,h-.027),p(o-.036,b+.069),p(o,b),p(o,.76)])
   }
   strip(body,glassRows.slice(0,5),glass);strip(body,glassRows.slice(4,7),id===1?paint:carbon);strip(body,glassRows.slice(6),glass)
   strip(body,rails,paint);strip(body,sideRows.slice(0,8),glass);strip(body,sideRows.slice(7),paint)
   line(carbon,.016,sideRows.slice(0,9).map(r=>r[2]))
   line(carbon,.022,[sideRows[5][0],sideRows[5][2]])
   line(paint,.029,[sideRows[7][0],sideRows[8][1],sideRows[9][2]])
   if(id===1)for(let i=0;i<6;i++)box(carbon,side*.34,1.29-i*.05,.813+i*.124,.69,.03,.076).rotation.x=.36
  }
  // Sculpted nose and tail
  for(const sign of [-1,1]){
   const z=ends(sign),h=hood(z),w=width(z)
   strip(body,[-1,-.985,-.95,-.9,-.78,-.5,0,.5,.78,.9,.95,.985,1].map(t=>{
    const x=w*t,a=Math.abs(t),b=sign*(.085*(1-a*a))
    return [[x*.96,.155,z],[x,.245,z+b*.77],[x,.37,z+b],[x,.49,z+b],[x,h-.087,z+b*.9],[x*.994,h-.033,z+b*.47],[x*.94,h+.001,z],[x*.82,h+.01,z-.07*sign]]
   }),paint)
   box(carbon,0,.141,z-.029*sign,1.922,.096,.305,.035)
  }
  box(trim,0,.328,-2.397,1.26,.261,.09)
  for(const side of [-1,1]){
   box(carbon,.756*side,.331,-2.364,.313,.256,.079,.036)
   box(glass,.641*side,.573,-2.392,.548,.104,.085,.04).rotation.z=side*.085
   box(white,.642*side,.585,-2.44,.481,.026,.022).rotation.z=side*.085
   for(let j=0;j<3;j++)box(carbon,.546*side,.811+j*.005,-1.496+.108*j,.214,.021,.058).rotation.y=side*.18
  }
  box(carbon,0,.733,2.343,1.823,.241,.102,.055)
  box(trim,0,.739,2.393,1.752,.184,.022)
  box(red,0,.788,2.412,1.579,.033,.021)
  box(led,0,.79,2.425,1.568,.014,.012,0)
  box(carbon,0,.281,2.329,1.825,.257,.176,.047)
  box(trim,0,.351,2.405,1.69,.128,.029)
  for(let i=-3;i<=3;i++)box(dark,i*.166,.188,2.404,.025,.155,.21,.006).rotation.x=.23
  for(const side of [-1,1]){
   const x=side*.641
   if(id===1){
    for(let j=0;j<2;j++)mesh(body,new T.TorusGeometry(.072,.017,8,32),led,side*(.54+.204*j),.725,2.431)
   }else{
    for(let j=0;j< (id===0?3:4);j++){
     const dx=side*(.413+j*.134)
     box(red,dx,.733,2.416,.098,.134,.021).rotation.z=-.36*side
     box(led,dx,.738,2.432,.054,.112,.017).rotation.z=-.36*side
    }
    line(led,.012,[[side*.351,.796,2.434],[side*.836,.796,2.433],[side*.84,.687,2.433],[side*.471,.674,2.433]])
   }
   box(red,x,.468,2.35,.37,.039,.046)
   for(let j=0;j<2;j++){
    const ex=x+j*.148*side
    mesh(body,new T.CylinderGeometry(.072,.071,.145,32),steel,ex,.296,2.441).rotation.x=Math.PI/2
    mesh(body,new T.CircleGeometry(.059,32),trim,ex,.296,2.515)
    mesh(body,new T.TorusGeometry(.064,.005,6,32),dark,ex,.296,2.516)
   }
  }
  const plate=canvas(512,148,(g,w,h)=>{
   g.fillStyle='#13141b';g.fillRect(0,0,w,h);g.strokeStyle='#b3b6bf';g.lineWidth=7;g.strokeRect(4,4,504,140)
   g.fillStyle='white';g.font='bold 104px Arial';g.textAlign='center';g.fillText('APEX',256,112)
   g.fillStyle='#d2fc45';g.fillRect(29,36,9,76);g.fillRect(46,36,9,76)
  })
  mesh(body,new T.PlaneGeometry(.484,.141),new T.MeshBasicMaterial({map:plate}),0,.498,2.386)
  const badge=canvas(512,80,g=>{g.fillStyle='white';g.textAlign='center';g.font='bold 52px Arial';g.fillText(spec.name.split(' ')[0].split('').join('  '),256,60)})
  mesh(body,new T.PlaneGeometry(.516,.08),new T.MeshBasicMaterial({map:badge,transparent:true}),0,.706,2.434)
  box(carbon,0,.967,2.228,1.876,.055,.174,.023).rotation.x=-.13
  if(id!==1){
   let wing=id===0?1.173:1.325
   for(const side of [-1,1]){
    box(dark,side*.54,(wing+.952)/2,2.081,.043,wing-.93,.11).rotation.x=.32
    box(carbon,side*1.004,wing,2.126,.036,.151,.369,.018).rotation.x=-.12
    box(paint,side*1.024,wing+.031,2.121,.007,.026,.316,0).rotation.x=-.12
   }
   box(carbon,0,wing,2.127,2.008,.052,.283,.021).rotation.x=-.135
   box(dark,0,wing+.031,2.257,2,.04,.041)
  }
 }
 const glow=canvas(128,128,(g,w,h)=>{
  let f=g.createRadialGradient(64,64,0,64,64,64)
  f.addColorStop(0,'#ff2b0a');f.addColorStop(.39,'#ed130477');f.addColorStop(1,'#df020000');g.fillStyle=f;g.fillRect(0,0,w,h)
 })
 const length=spec.size?spec.size[0]/2:2.46
 const tail=spec.hp?.82:spec.size?.79:.75
 const flare=new T.SpriteMaterial({map:glow,transparent:true,blending:T.AdditiveBlending,depthWrite:false,opacity:.51})
 for(const side of [-1,1]){
  const light=new T.Sprite(flare);light.position.set(.628*side,tail,length+.018);light.scale.set(.68,.285,1);body.add(light)
 }
 batch(body);body.traverse(k=>{if(k.isMesh)k.castShadow=true})
 if(!spec.size||spec.aero)for(const side of [-1,1])for(const z of [-axle,axle]){
  const hub=new T.Group(),rim=new T.Group();hub.add(rim);root.add(hub);hub.position.set(side*(.873+wide),.36,z)
  wheels.push({hub,rim,index:(z<0?0:2)+(side>0?1:0)})
  const cylinder=(m,r,d,x)=>{const geo=new T.CylinderGeometry(r,r,d,48);mesh(rim,geo,m,x*side,0,0).rotation.z=Math.PI/2}
  const ring=(m,r,t,x)=>{mesh(rim,new T.TorusGeometry(r,t,8,48),m,x*side,0,0).rotation.y=Math.PI/2}
  cylinder(rubber,.359,.255,0);ring(rubber,.315,.046,.104)
  cylinder(trim,.289,.017,.139);ring(steel,.273,.01,.151)
  cylinder(dark,.213,.018,.15);ring(steel,.18,.006,.16)
  box(red,side*.167,.042,.162,.028,.178,.074,.012,hub)
  for(let i=0;i<10;i++){
   let a=i*Math.PI/5
   box(id===2?steel:dark,side*.188,.153*Math.cos(a),.153*Math.sin(a),.041,.245,.027,.007,rim).rotation.x=a+side*.157
   box(steel,side*.211,.164*Math.cos(a),.164*Math.sin(a),.005,.218,.006,0,rim).rotation.x=a+side*.157
  }
  cylinder(dark,.072,.054,.196);cylinder(steel,.036,.014,.227)
  batch(rim)
  rim.children.forEach(k=>k.castShadow=true)
 }
 const shade=canvas(256,512,g=>{
  g.filter='blur(14px)';g.fillStyle='black';g.fillRect(35,41,186,430)
 })
 // Tight contact shadows underneath the tyres.
 const contact=canvas(64,64,g=>{
  const f=g.createRadialGradient(32,32,4,32,32,31)
  f.addColorStop(0,'black');f.addColorStop(1,'#0000');g.fillStyle=f;g.fillRect(0,0,64,64)
 })
 for(const {hub} of wheels){
  const spot=mesh(root,new T.PlaneGeometry(.74,1.14),new T.MeshBasicMaterial({map:contact,transparent:true,opacity:.94,depthWrite:false}),hub.position.x,.028,hub.position.z)
  spot.rotation.x=-Math.PI/2
 }
 const shadow=mesh(root,new T.PlaneGeometry(2.86,5.57),new T.MeshBasicMaterial({map:shade,transparent:true,opacity:.89,depthWrite:false}),0,.023,0)
 shadow.rotation.x=-Math.PI/2
 const indicators=[],amber=new T.MeshBasicMaterial({color:0xffa009,toneMapped:false})
 for(const side of [-1,1])for(const rear of [true,false]){
  const depth=spec.size?length-(spec.hp?.004:.047):length+.005
  const lamp=box(amber,side*.753,rear?tail:spec.hp?.716:.655,(rear?1:-1)*depth,.175,.032,.028,.013)
  if(spec.size)lamp.rotation.y=(rear?1:-1)*side*(spec.hp?.29:.446)
  lamp.userData.side=side;lamp.visible=false;indicators.push(lamp)
 }
 return {root,body,wheels,led,paint,flare,indicators,transform}
}
