// Run after the production build. Everything stays in the browser, including fonts.
import {readFileSync,writeFileSync,readdirSync} from 'node:fs'
const read=p=>readFileSync(p,'utf8')
const uri=(p,type)=>'data:'+type+';base64,'+readFileSync(p).toString('base64')
const assets='dist/assets/'
const bundle=suffix=>read(assets+readdirSync(assets).find(n=>n.endsWith(suffix)))
const files={}
for(const file of readdirSync('public')){
 if(/\.(hdr|jpg|webp|bin|wav)$/.test(file))files[file]=uri('public/'+file,file.endsWith('webp')?'image/webp':file.endsWith('jpg')?'image/jpeg':file.endsWith('wav')?'audio/wav':'application/octet-stream')
}
const css=bundle('.css').replace(/url\(\.\/([^)]+)\)/g,(_,name)=>'url('+uri(assets+name,'font/'+name.split('.').pop())+')')
const code=bundle('.js').replaceAll('</script','<\\/script')
const licenses=read('AUDIO.md')+'\n'+read('EGYPT.md')+'\n'+['three','@fontsource/barlow-condensed','@fontsource/chakra-petch','@fontsource/cairo'].map(pkg=>pkg+'\n'+read('node_modules/'+pkg+'/LICENSE')).join('\n\n')
const page=read('dist/index.html').replace(/<script type="module"[^>]*><\/script>/,'')
.replace(/<link rel="stylesheet"[^>]*>/,()=>'<style>'+css+'</style>')
.replace('</body>',()=>'<script type="application/json" id="licenses">'+JSON.stringify(licenses)+'</script><script>window.apexFiles='+JSON.stringify(files)+'</script><script type="module">'+code+'</script></body>')
writeFileSync('dist/APEX-DRIFT.html',page)
