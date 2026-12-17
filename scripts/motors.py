"""Prepare RPM anchors. See AUDIO.md for input recordings and licences.
Inputs are mono PCM16 at 24000 Hz. Requires scipy and numpy."""
import numpy as np
from scipy.signal import butter,sosfilt,iirpeak,lfilter
from scipy.io import wavfile
sr=24000
rng=np.random.default_rng(826)
def unit(x):
 return (x-np.mean(x))/(np.std(x)+1e-9)
def band(x,lo,hi):
 return sosfilt(butter(3,(lo,hi),fs=sr,btype='bandpass',output='sos'),x)
def resonance(x,hz,q):
 return unit(lfilter(*iirpeak(hz,q,fs=sr),x))
def bank(key,take,clips,pulses,peaks):
 rate,source=wavfile.read(str(take)+'.wav')
 assert rate==sr
 samples=[]
 for idx,(rpm,(start,base)) in enumerate(zip([900,1500,2400,3600,5000,6600],clips)):
  # 1.2 s contains an integer number of four-stroke cycles at each anchor.
  length=int(sr*1.2);fade=int(sr*.084)
  t=np.arange(length+fade)/sr
  y=np.interp((start+t*rpm/base)*sr,np.arange(len(source)),source.astype(float))
  mic=unit(band(y,34 if idx<2 else 74,6900))
  mic=np.tanh(mic*.68)
  # Different bank arrival times, collector resonances and cylinder levels.
  wave=np.zeros_like(t)
  for n in range(int(t[-1]*rpm/120)+1):
   for i,level in enumerate(pulses):
    delay=(.00013 if key=='G82' else .00048) if level<.85 else 0
    j=round(sr*((n+i/len(pulses))*120/rpm+delay+rng.normal(0,.000037)))
    if 0<=j<len(t):wave[j]+=level*rng.uniform(.84,1.16)
  fire=unit(band(wave,38,490+idx*152))
  gas=unit(band(rng.normal(size=len(t)),154,3300))
  chamber=unit(sum(resonance(fire+gas*.32,hz,2.8+i)*amp for i,(hz,amp) in enumerate(peaks)))
  tone=.87*unit(mic)+.69*chamber+.6*fire+.12*gas*abs(fire)
  x=np.tanh(.55*unit(tone))
  blend=np.sin(np.linspace(0,np.pi/2,fade))**2
  x[:fade]=blend*x[:fade]+(1-blend)*x[-fade:]
  samples.extend(.188*unit(x[:length]))
 wavfile.write(key+'.wav',sr,(np.clip(samples,-.95,.95)*32767).astype('int16'))
bank('G82',335,[(68,665),(41,834),(155.7,2150),(163.2,2650),(181.65,3050),(190.8,3030)],
 [1,.78,.96,.76,1.04,.8],[(151,1),(319,.87),(657,.47),(1410,.22)])
bank('F90',755,[(3,780),(8.4,1360),(12.8,1480),(16.6,1620),(18.7,1610),(8.8,1730)],
 [1,.73,.82,1,.74,1,.93,.72],[(106,1),(225,.79),(432,.54),(1120,.23)])
bank('SRT',760,[(40,815),(129,1200),(185,1920),(109.6,2720),(157.5,2580),(109,2440)],
 [1,.46,1,.92,.52,1,.49,.54],[(84,1),(157,1.1),(378,.72),(846,.44)])
