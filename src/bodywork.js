import * as T from 'three'
import {mesh,strip,canvas,batch,mat} from './geometry.js'

const both=[-1,1]
const sample=(n,f)=>Array.from({length:n+1},(_,i)=>f(i/n))
const bell=x=>Math.exp(-x*x)
const blend=(a,b,t)=>a+(b-a)*t

// Body stations are in metres, measured from the midpoint of the axles.
// The structural skin, wheel arches and glass all use the same belt line.
export function buildBody(ctx){
 const {spec:s,body,paint,carbon,rubber,trim,steel,dark,glass,box,line}=ctx
 const dodge=s.model==='SRT',saloon=s.model==='F90'
 const L=s.size[0]/2,W=s.size[1]/2,H=s.size[2],A=s.wheelbase/2
 const round=dodge?.125:.193,end=L-round
 const fender=z=>bell((Math.abs(z)-A)/.52)
 const width=z=>W-(dodge?.062:.036)*(1-fender(z))-.015*bell((Math.abs(z)-end)/.23)-.014*bell((Math.abs(z)-end)/.074)
 const deck=z=>(dodge?.972:.912)+.039*z-(dodge?.051:.106)*Math.max(0,-z-1.27)**1.6
   -.034*bell((z-end)/.31)+(saloon?.019:0)
 const R=dodge?.396:.38,tyre=dodge?.358:.348
 for(const side of both){
  const rows=[],lips=[[],[]]
  for(let i=0;i<=320;i++){
   const z=end*(i/160-1),a=Math.abs(Math.abs(z)-A),w=width(z),h=deck(z)
   const bottom=a<R?tyre+Math.sqrt(R*R-a*a):.146
   const shoulder=h-.042+.053*fender(z)
   const p=(x,y)=>[side*x,y,z]
   const curve=(x,y)=>p(x,Math.max(y,bottom))
   rows.push([p(0,h+.019),p(.36,h+.014),p(.56,h+.003),p(.69,h+.012),p(w-.134,shoulder+.049),
    p(w-.065,shoulder+.028),p(w-.02,shoulder),curve(w-.008,shoulder-.051),
    curve(w,shoulder-.067),curve(w-.004,shoulder-.086),curve(w-.012,.57),
    curve(w-.042,.316),curve(w-.018,.226),curve(w-.012,.17),p(w-.033,bottom),p(w-.16,bottom)])
   if(a<R){
    const lip=lips[+(z>0)],d=dodge?.095:.055
    const dz=(z-Math.sign(z)*A)/R,dy=(bottom-tyre)/R
    lip.push([[side*(w-.055),bottom-.002,z],p(w+.003,bottom),
     [side*(w+.008),bottom+dy*d*.42,z+dz*d*.42],
     [side*(w-.001),bottom+dy*d*.79,z+dz*d*.79],[side*(w-.049),bottom+dy*d,z+dz*d]])
   }
  }
  strip(body,rows,paint)
  for(const [j,lip] of lips.entries()){
   for(const k of [0,lip.length-1]){
    const foot=lip[k].map(([x,,z])=>[x,.152,z])
    if(k)lip.push(foot);else lip.unshift(foot)
   }
   strip(body,lip,paint)
   line(trim,.006,lip.map(r=>r[1]))
   if(dodge)line(dark,.003,lip.map(r=>r[3]))
   mesh(body,new T.CylinderGeometry(R,R,.23,48),rubber,side*(W-.245),tyre,both[j]*A).rotation.z=Math.PI/2
  }
  box(carbon,side*(W-.07),.144,0,.137,.072,2*A-.74,.023)
  box(paint,side*(W-.071),.206,0,.102,.091,2*A-.78,.027)
  // Pressed door contours and recessed handles.
  const seam=pts=>line(trim,.0036,pts.map(([z,y,offset])=>[side*(width(z)-offset),y,z]))
  for(const z of saloon?[.045,.969]:[dodge?.649:.555]){
   seam([[z,deck(z)-.028,.015],[z,.756,.001],[z,.574,.011],[z-.066,.343,.031],[z-.174,.232,.014]])
   const x=side*(width(z-.16)-.008)
   box(dark,x,.725,z-.16,.028,.041,.195,.019)
   box(paint,x+side*.009,.733,z-.16,.034,.031,.19,.014)
  }
  seam([[-.828,.827,.016],[-.869,.732,0],[-.884,.57,.01],[-.847,.353,.029],[-.784,.235,.017]])
  if(!dodge){
   box(trim,side*(width(-.972)-.007),.657,-.971,.032,.091,.171,.016).rotation.x=.13
   box(steel,side*width(-.965),.68,-.965,.024,.012,.161)
  }
  const y=dodge?1.043:1.005
  line(carbon,.026,[[side*.794,y-.13,-.672],[side*.918,y-.063,-.657],[side*1.01,y-.02,-.676]])
  for(const [m,dy,dz,h,w,l] of [[carbon,0,0,.104,.226,.154],[dodge?paint:dark,.033,-.012,.073,.228,.144],[steel,0,.074,.072,.186,.012]]){
   box(m,side*1.017,y+dy,-.684+dz,w,h,l,.034).rotation.y=side*.24
  }
 }
 box(trim,0,.169,0,1.53,.066,2*end)
 // Roof stations [longitudinal position, drop from peak, half width].
 const roof=saloon?
  [[-1.19,.61,.722],[-.78,.351,.689],[-.415,.114,.642],[-.27,.056,.636],[.06,.031,.639],[.48,.03,.641],[.774,.044,.647],[.957,.083,.658],[1.256,.273,.687],[1.65,.529,.73]]:
  dodge?
  [[-1.04,.56,.77],[-.7,.337,.727],[-.371,.115,.688],[-.23,.052,.679],[.32,.03,.67],[.596,.03,.669],[.833,.044,.674],[.985,.089,.687],[1.272,.277,.717],[1.624,.493,.751]]:
  [[-1.095,.55,.734],[-.702,.316,.689],[-.367,.117,.641],[-.19,.057,.627],[.23,.03,.63],[.479,.036,.636],[.729,.068,.643],[.917,.119,.652],[1.203,.241,.681],[1.653,.459,.718]]
 for(const side of both){
  const top=[],rail=[],windows=[]
  for(const [z,drop,w] of roof){
   const h=H-drop,b=deck(z)+.009,o=width(z)-.076
   const p=(x,y)=>[side*x,y,z]
   top.push([p(0,h+.03),p(.47*w,h+.026),p(.82*w,h+.013),p(w,h)])
   rail.push([p(w,h),p(w+.034,h-.008),p(w+.052,h-.032)])
   windows.push([p(w+.052,h-.032),p((w+.052+o)*.5,(h+b)*.5),p(o,b),p(o,.77)])
  }
  strip(body,top.slice(0,4),glass);strip(body,top.slice(3,7),dodge?paint:carbon);strip(body,top.slice(6),glass)
  strip(body,rail,paint)
  // Kink in the rear quarter window, with a solid sloping C pillar.
  const j=dodge?7:8
  const corner=windows[j]
  corner[1][2]-=.019;corner[2][2]-=saloon?.117:.148
  strip(body,windows.slice(0,j+1),glass);strip(body,windows.slice(j),paint)
  line(trim,.012,windows.slice(0,j+1).map(r=>r[2]))
  line(trim,.014,windows.slice(0,j+1).map(r=>r[0]))
  line(trim,.014,corner.slice(0,3))
  const pillar=windows[saloon?4:5]
  line(trim,saloon?.043:.019,[pillar[0],pillar[2]])
  line(paint,.022,rail.slice(0,4).map(r=>r[2]))
 }
 if(!dodge)box(carbon,0,H-.019,.646,.062,.088,.18,.029).rotation.x=.32
 // Wrap the bumpers around the corners. Lights, grilles and mouldings
 // are projected onto the same surface, with small depth offsets.
 const face=(sign,x,y,depth=0)=>[x,y,sign*(L-round*(x/width(end))**4+depth)]
 for(const sign of both){
  const z=sign*end,h=deck(z),w=width(z)
  strip(body,sample(64,t=>{
   const u=2*t-1,x=w*u,a=Math.abs(u)
   const p=(y,d=0)=>face(sign,x,y,d-.048*a**18)
   const crown=h+.018-.046*a**6
   return [[x*.965,.148,z],p(.15,-.046),p(.253,-.009),p(.422),p(.486),p(.514),p(.56,-.012),
    p(crown-.193,-.013),p(crown-.08,-.014),p(crown-.031,-.027),p(crown-.008,-.054),
    [x*.956,crown,z-sign*.071]]
  }),paint)
 }
 for(const sign of both)for(const side of both){
  const z=sign*end,w=width(z),h=deck(z)
  strip(body,sample(14,t=>{
   const x=w-.078*t*t,y=h-.035
   const at=(height,depth)=>face(sign,x*side,height,depth-.048*(x/w)**18-.018*(1-t)**2)
   return [at(.152,-.041),at(.254,-.01),at(.45,0),at(.58,-.012),at(y-.092,-.014),at(y-.035,-.027),at(y-.013,-.054)]
  }),paint)
 }
 const parts={...ctx,face,L,dodge,saloon,deck,end}
 fascias(parts)
 rollingStock({...ctx,A,tyre,dodge,saloon})
}

function fascias({body,face,L,dodge,saloon,deck,end,carbon,trim,dark,paint,steel,led,white,red,glass,box,line}){
 const black=mat(0x060609,.36,.18),lens=mat(0x370307,.35,.12)
 const ink=new T.MeshBasicMaterial({color:0x07070a,side:T.DoubleSide})
 // Subdivide the trim so straight edges follow the curved bumper.
 const panel=(m,sign,rows,d=.012)=>{
  const grid=[]
  rows.forEach((row,i)=>{
   const last=rows[i-1]||row,n=Math.max(1,Math.ceil(Math.abs(row[0]-last[0])/.04))
   for(let k=1;k<=n;k++){
    const [x,lo,hi]=row.map((v,j)=>blend(last[j],v,k/n))
    grid.push([face(sign,x,lo,d),face(sign,x,hi,d)])
   }
  })
  strip(body,grid,m)
 }
 const ribbon=(m,r,sign,pts,d=.022)=>line(m,r,pts.map(([x,y])=>face(sign,x,y,d)))
 const text=(label,x,y,w,h,sign=1,d=.019)=>{
  const tex=canvas(512,128,g=>{
   g.font='italic 900 98px Arial';g.fillStyle='#eaf1ff';g.textAlign='center'
   g.fillText(label,256,100,494)
  })
  const item=mesh(body,new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map:tex,transparent:true}),...face(sign,x,y,d))
  item.rotation.y=(sign<0?Math.PI:0)+sign*x**3*.93
 }
 for(const side of both){
  const skin=(m,sign,rows,d)=>panel(m,sign,rows.map(([x,a,b])=>[side*x,a,b]),d)
  const pipe=(m,r,sign,pts,d)=>ribbon(m,r,sign,pts.map(([x,y])=>[side*x,y]),d)
  const lip=deck(end)+.012
  strip(body,sample(24,t=>{
   const x=t*side*(dodge?.883:.814),h=lip-.024*t**4
   return [face(1,x,h-.049,-.079),face(1,x,h+.016,-.144),face(1,x,h+(dodge?.093:.044),-.014),
    face(1,x,h+(dodge?.08:.027),.018),face(1,x,h-.04,-.021)]
  }),carbon)
  skin(carbon,-1,[[0,.117,.168],[.59,.116,.17],[.811,.12,.183],[.904,.14,.19]],.014)
  skin(carbon,1,[[0,.129,.332],[.367,.12,.33],[.531,.117,.325],[.787,.14,.365],[.89,.164,.421]],.009)
  pipe(dark,.009,1,[[0,.336],[.43,.332],[.71,.355],[.88,.408]])
  if(dodge){
   // Redeye twin hood scoops, full-width split grilles and halo inlets.
   const scoop=z=>deck(z)+.014
   strip(body,sample(14,t=>{
    const z=-2.066+.895*t,h=scoop(z),rise=.086*(1-t**1.46)
    return [[.084*side,h-.01,z],[.151*side,h+rise*.91,z],[.257*side,h+rise,z],
     [.402*side,h+rise*.91,z],[.508*side,h-.013,z]]
   }),paint)
   box(carbon,.277*side,scoop(-2.066)+.036,-2.068,.306,.076,.047,.026)
   box(ink,.277*side,scoop(-2.066)+.035,-2.093,.26,.051,.01,.005)
   skin(black,-1,[[0,.559,.816],[.32,.559,.816],[.481,.557,.811],[.675,.555,.805],[.805,.564,.793],[.872,.588,.763],[.894,.64,.727]])
   skin(trim,-1,[[0,.22,.471],[.41,.22,.471],[.62,.217,.46],[.828,.227,.437],[.86,.26,.391]])
   for(let j=0;j<5;j++)pipe(carbon,.008,-1,[[0,.262+j*.04],[.37,.262+j*.04],[.607,.262+j*.04],[.8,.263+j*.036]])
   for(let j=0;j<4;j++)pipe(carbon,.005,-1,[[0,.607+j*.049],[.388,.607+j*.049]])
   for(const x of [.515,.747]){
    const center=face(-1,x*side,.682,.035)
    for(const [r,m,depth] of [[.112,dark,0],[.099,ink,.003],[.058,x>.6?glass:trim,.006]]){
     mesh(body,new T.CircleGeometry(r,48),m,center[0],center[1],center[2]-depth).rotation.y=Math.PI-x**3*side*.68
    }
    for(const [m,r,t] of [[steel,.103,.007],[white,.087,.009],[carbon,.066,.008]]){
     mesh(body,new T.TorusGeometry(r,t,8,48),m,center[0],center[1],center[2]-.009).rotation.y=Math.PI-x**3*side*.68
    }
   }
   // Two independent rounded light loops around smoked inserts.
   skin(black,1,[[0,.681,.955],[.285,.681,.954],[.512,.681,.952],[.71,.681,.95],[.825,.69,.939],[.87,.711,.921],[.907,.753,.879],[.912,.786,.856]])
   skin(lens,1,[[.182,.787,.862],[.213,.74,.902],[.298,.727,.913],[.611,.728,.909],[.79,.729,.901],[.836,.75,.883],[.859,.781,.851]],.018)
   const loop=[[.292,.892],[.552,.892],[.761,.887],[.815,.868],[.829,.828],[.815,.775],[.773,.757],[.49,.756],[.285,.756],[.232,.771],[.218,.82],[.236,.87],[.292,.892],[.39,.892]]
   pipe(red,.026,1,loop,.024);pipe(led,.012,1,loop,.049)
   pipe(dark,.012,1,[[.258,.804],[.442,.804],[.755,.804]],.033)
   skin(red,1,[[.615,.459,.491],[.778,.462,.495],[.821,.477,.499]],.015)
   for(const [m,w,h,z] of [[dark,.329,.159,.009],[steel,.281,.108,.039],[ink,.247,.078,.054]]){
    box(m,side*.664,.246,face(1,.664,0,z)[2],w,h,.061,.027).rotation.y=side*.202
   }
  }else{
   // F90 shallow kidneys with upright blades vs G82 deep horizontal bars.
   const outline=saloon?[[.012,.674],[.075,.71],[.37,.69],[.427,.647],[.38,.514],[.301,.486],[.088,.49],[.024,.53],[.012,.674]]:
    [[.013,.69],[.108,.719],[.299,.691],[.344,.628],[.405,.279],[.356,.201],[.116,.202],[.047,.275],[.013,.69]]
   skin(ink,-1,saloon?[[.014,.528,.684],[.082,.49,.7],[.29,.487,.696],[.37,.51,.684],[.417,.602,.661]]:
    [[.018,.58,.697],[.054,.265,.71],[.106,.203,.713],[.298,.206,.683],[.351,.218,.601],[.4,.263,.305]])
   pipe(carbon,.025,-1,outline,.017);pipe(dark,.009,-1,outline,.042)
   if(saloon){
    for(let i=0;i<9;i++){
     const x=.052+i*.039
     pipe(dark,.009,-1,[[x,.512],[x+.019,.678]],.024)
    }
    skin(trim,-1,[[0,.202,.416],[.281,.201,.411],[.372,.219,.384],[.413,.243,.312]])
   }else for(let i=0;i<7;i++){
    const y=.259+i*.061
    pipe(dark,.011,-1,[[.079-i*.005,y],[.221,y-.003],[.371-i*.008,y+.009]],.023)
   }
   skin(black,-1,[[.438,.211,.307],[.532,.196,.437],[.698,.196,.469],[.801,.199,.49],[.866,.251,.502],[.876,.365,.493]])
   for(let j=0;j<4;j++)pipe(dark,.009,-1,[[.547,.244+.046*j],[.698,.255+.046*j],[.812,.274+.05*j]])
   if(saloon)for(let i=0;i<4;i++)pipe(carbon,.008,-1,[[0,.233+i*.042],[.33,.233+i*.042]])
   const start=saloon?.422:.36
   skin(glass,-1,[[start,.624,.681],[.488,.568,.692],[.611,.552,.696],[.732,.553,.702],[.826,.581,.704],[.874,.632,.697],[.882,.674,.692]])
   for(const x of [.523,.697]){
    mesh(body,new T.CircleGeometry(.049,24),black,...face(-1,x*side,.63,.02)).rotation.y=-side*x**3
    pipe(white,.011,-1,[[x-.068,.631],[x-.04,.59],[x+.029,.59],[x+.067,.643]])
   }
   pipe(white,.006,-1,[[.727,.668],[.787,.674],[.859,.688]])
   line(paint,.011,sample(15,t=>{
    const z=-end+.056+t*1.103
    return [side*(.27+t*.204),deck(z)+.014,z]
   }))
   // Sculpted outer lens and hooked guides wrapping around the boot.
   const x0=saloon?.241:.258
   skin(lens,1,[[x0,.786,.865],[.324,.743,.87],[.506,.73,.877],[.615,.685,.894],[.763,.682,.891],[.853,.706,.879],[.893,.741,.842],[.902,.772,.835]],.005)
   skin(red,1,[[.287,.801,.846],[.412,.766,.852],[.612,.751,.871],[.781,.745,.866],[.85,.751,.84],[.889,.775,.822]],.012)
   const guide=saloon?[[.266,.838],[.447,.839],[.602,.85],[.78,.848],[.849,.833],[.826,.768],[.75,.743],[.577,.747]]:
    [[.276,.827],[.418,.819],[.56,.836],[.671,.857],[.805,.85],[.85,.827],[.84,.784],[.706,.766],[.617,.779]]
   pipe(led,.016,1,guide,.028)
   pipe(led,.007,1,[[.32,.796],[.453,.79],[.582,.807],[.694,.817]],.026)
   pipe(steel,.007,1,[[.371,.758],[.459,.756],[.527,.762]])
   skin(carbon,1,[[.804,.381,.417],[.841,.392,.606],[.869,.419,.638],[.885,.505,.617]])
   pipe(red,.012,1,[[.603,.433],[.699,.441],[.799,.461]])
   for(const x of [.523,.658]){
    const z=face(1,x,0,.036)[2]
    mesh(body,new T.CylinderGeometry(.064,.064,.106,32),dark,x*side,.237,z-.026).rotation.x=Math.PI/2
    mesh(body,new T.CircleGeometry(.058,32),ink,x*side,.237,z+.031)
    mesh(body,new T.TorusGeometry(.058,.006,8,32),steel,x*side,.237,z+.032)
   }
  }
 }
 for(let i=-2;i<=2;i++)box(dark,i*.155,.21,L-.026,.019,.157,.144,.005).rotation.x=.31
 if(dodge){
  text('D O D G E',0,.824,.341,.064)
  text('SRT',-.254,.684,.22,.084,-1)
 }else{
  const badge=canvas(256,256,g=>{
   const disk=(radius,color,a=0,b=2*Math.PI)=>{
    g.fillStyle=color;g.beginPath();g.moveTo(128,128);g.arc(128,128,radius,a,b);g.fill()
   }
   disk(127,'#d2dfec');disk(114,'#11131b');disk(81,'white')
   disk(80,'#2992e9',0,Math.PI/2);disk(80,'#2992e9',Math.PI,1.5*Math.PI)
   g.fillStyle='white';g.font='bold 28px Arial';g.textAlign='center';g.fillText('B M W',128,42)
  })
  for(const sign of both){
   const logo=mesh(body,new T.CircleGeometry(.052,40),new T.MeshBasicMaterial({map:badge}),0,sign<0?.765:.808,sign*(L+.009))
   if(sign<0)logo.rotation.set(-.7,Math.PI,0)
  }
  text(saloon?'M5':'M4',.474,.668,.153,.071)
  for(const [j,color] of [0x45bbff,0x254cbb,0xea1535].entries()){
   box(new T.MeshBasicMaterial({color}),.355+.021*j,.669,L+.012,.018,.04,.006,0).rotation.z=-.31
  }
 }
 const plate=canvas(512,148,(g,w,h)=>{
  g.fillStyle='#10111a';g.fillRect(0,0,w,h);g.strokeStyle='#cad0df';g.lineWidth=6;g.strokeRect(6,6,500,136)
  g.fillStyle='white';g.font='bold 98px Arial';g.textAlign='center'
  g.fillText(dodge?'REDEYE':saloon?'F90  M5':'G82  M4',256,111,450)
 })
 const y=dodge?.526:.56
 box(black,0,y,L,.558,.183,.027,.012)
 mesh(body,new T.PlaneGeometry(.509,.148),new T.MeshBasicMaterial({map:plate}),0,y,L+.015)
}

function rollingStock({spec,root,wheels,box,A,tyre,dodge,saloon,rubber,trim,steel,dark,carbon}){
 const brake=mat(0xbf1107,.29,.24)
 for(const side of both)for(const z of [-A,A]){
  const hub=new T.Group(),rim=new T.Group(),axle=+(z>0)
  hub.add(rim);root.add(hub)
  hub.position.set(side*spec.track[axle]/2,tyre,z)
  wheels.push({hub,rim,index:2*axle+(side>0?1:0)})
  const half=dodge?.1525:axle?.1425:.1375
  const disk=(m,r,d,x)=>mesh(rim,new T.CylinderGeometry(r,r,d,56),m,x*side).rotation.z=Math.PI/2
  const ring=(m,r,t,x)=>mesh(rim,new T.TorusGeometry(r,t,7,56),m,x*side).rotation.y=Math.PI/2
  disk(rubber,tyre,2*half-.071,0)
  for(const k of both)ring(rubber,tyre-.038,.038,k*(half-.036))
  disk(trim,.277,.015,half-.019);ring(trim,.297,.003,half)
  disk(dark,.207,.021,half-.004);ring(steel,.192,.004,half+.008)
  ring(dodge?dark:steel,.252,.009,half+.028)
  box(brake,side*(half+.01),.02,.174,.017,.164,.065,.009,hub)
  const n=dodge?5:saloon?5:8
  for(let i=0;i<n;i++)for(const k of both){
   const a=i*Math.PI*2/n+k*(dodge?.183:.108)
   const spoke=(m,x,w,d)=>box(m,side*x,.151*Math.cos(a),.151*Math.sin(a),d,.22,w,0,rim).rotation.x=a+k*.216
   spoke(carbon,half+.028,dodge?.041:.033,.026)
   spoke(dodge?dark:steel,half+.043,dodge?.023:.012,.005)
  }
  disk(dark,.063,.04,half+.026);disk(steel,.035,.007,half+.048);disk(carbon,.029,.006,half+.053)
  batch(rim)
  rim.children.forEach(k=>k.castShadow=true)
 }
}
