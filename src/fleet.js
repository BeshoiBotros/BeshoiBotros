// Original traffic silhouettes inspired by vehicles seen on Egyptian roads.
// Dimensions in metres and representative operating masses in kg.
export const styles={
 sunny:{length:4.43,width:1.70,height:1.51,axle:2.60,mass:1200,belt:.933,light:.797},
 verna:{length:4.27,width:1.68,height:1.40,axle:2.44,mass:1110,belt:.858,light:.726},
 corolla:{length:4.63,width:1.78,height:1.44,axle:2.70,mass:1370,belt:.93,light:.804},
 tucson:{length:4.50,width:1.865,height:1.65,axle:2.68,mass:1610,belt:1.04,light:.947},
 hiace:{length:4.84,width:1.88,height:2.09,axle:2.61,mass:2350,belt:1.19,light:.824},
 dababa:{length:5.04,width:1.78,height:1.72,axle:3.09,mass:1880,belt:1.058,light:.747}
}
export const fleet=[
 ['hiace',0xe6e5df],['corolla',0x828791],['tucson',0x242933],
 ['verna',0xf1f2ed,'taxi'],['hiace',0xf7f5ee],['sunny',0x8a2228],
 ['dababa',0x1773a1],['corolla',0xe9eceb],['sunny',0xbfc1be],
 ['verna',0x726d5f],['tucson',0x922637],['dababa',0xf0ece2],
 ['corolla',0x32465d],['sunny',0xeceee9],['verna',0x6a8e99]
].map(([type,paint,taxi])=>({...styles[type],type,paint,taxi:!!taxi}))
export const vehicleSpec=id=>fleet[id%fleet.length]
