const $ = id => document.getElementById(id)
let state, page, timer, lastOutputs='', lastTracks=''
const fields=['songMode','runtime','initial','dataset','models','language','prompt','sampleLyrics','adapter']
const esc = value => String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
function notify(text){
  clearTimeout(timer)
  $('message').textContent=text
  timer=setTimeout(()=>$('message').textContent='',6000)
}
async function post(data,url='/action'){
  const form=data instanceof FormData
  const response=await fetch(url,{method:'POST',headers:form?{'X-Studio':'1'}:{'X-Studio':'1','Content-Type':'application/json'},body:form?data:JSON.stringify(data)})
  if(!response.ok) throw Error(new DOMParser().parseFromString(await response.text(),'text/html').body.textContent)
  return response.json()
}
window.onunhandledrejection=e=>notify(e.reason.message)
function inputs(target,specs){
  for(const [id,label,value,min,max,step=1] of specs){
    fields.push(id)
    $(target).insertAdjacentHTML('beforeend','<label>'+label+'<input id="'+id+'" value="'+value+'" '+(min===undefined?'':'type="number" required min="'+min+'" max="'+max+'" step="'+step+'"')+'></label>')
  }
}
inputs('parameters',[
 ['name','Run name','Session 01'],['rank','Rank',64,1,256],['alpha','Alpha',64,1,512],
 ['lr','Learning rate',0.0001,0.0000001,0.1,'any'],['steps','Total steps',750,1,100000],
 ['save','Save every',150,1,100000],['validate','Validate every',50,1,100000],
 ['seconds','Clip seconds',60,5,600],['accum','Gradient accumulation',1,1,128],
 ['dropout','Dropout',0.05,0,0.95,'any'],['decay','Weight decay',0.01,0,1,'any'],
 ['clip','Gradient clipping',1,0.01,100,'any'],
 ['trainSeed','Training seed',7,0,4294967295],['beta2','AdamW β2',0.99,0,0.999999,'any']])
inputs('generation',[['seed','Seed',82416,0,4294967295],['duration','Seconds (10–600)',60,10,600],
 ['strength','LoRA strength',1,0,2,'any'],['dit','DiT steps',15,1,100],['cfg','CFG',1,1,20,'any']])
$('seed').min='-1'
function clipInfo(){
  const full=$('songMode').value==='full'
  const seconds=$('seconds')
  seconds.disabled=full
  seconds.parentElement.hidden=full
  seconds.parentElement.style.display=full?'none':''
  $('clipInfo').textContent=full
    ? 'Train on each entire song with its full lyrics. Missing audio tokens are prepared automatically. No sync needed. Longer songs use more GPU memory.'
    : 'Training picks random clips up to '+(seconds.value||'…')+' seconds long. Missing audio tokens and word timings are prepared automatically. Whisper aligns existing lyrics for clips. Use Transcribe missing lyrics first if you need lyrics.'
}
$('songMode').onchange=clipInfo
$('seconds').addEventListener('input',clipInfo)
const seedLabel=$('seed').parentElement
seedLabel.className='seedLabel'
seedLabel.firstChild.textContent='Seed (−1 = random)'
seedLabel.insertAdjacentHTML('beforeend','<button type="button" id="dice" title="Random seed each generation" aria-label="Random seed each generation">🎲</button>')
$('dice').onclick=()=>{$('seed').value='-1';notify('Random seed on every generation')}
const trainingDefaults=Object.fromEntries([...$('parameters').querySelectorAll('input[type=number]')].map(input=>[input.id,input.defaultValue]))
function defaultRun(current){
  return {...current,...trainingDefaults,songMode:'clips',initial:'',seed:'82416',samples:true,baseline:false,
    plans:[{duration:'60',seed:'82416',prompt:current.prompt||'reggaeton',
      sampleLyrics:current.sampleLyrics||'',cfg:'1',strength:'1',dit:'15'}]}
}
function loadDraft(){
  const saved=JSON.parse(localStorage.getItem('config')||'null')
  if(!saved) return defaultRun({})
  if(saved.defaultsVersion>=12) return saved
  const previous={rank:'32',alpha:'32',steps:'50',save:'25',validate:'10',
    lr:'0.0001',seconds:'60',accum:'1',dropout:'0.05',decay:'0.01',clip:'1'}
  if(!saved.defaultsVersion) Object.assign(previous,{steps:'150',validate:'25'})
  const untouched=Object.entries(previous).every(([k,v])=>saved[k]===v)
    && !saved.initial && saved.seed==='82416' && saved.name==='Session 01'
  if(!untouched) return saved
  const preset=defaultRun(saved)
  if(!saved.defaultsVersion && !saved.plans?.length && !saved.samples) return preset
  if(saved.defaultsVersion===10 && saved.plans?.length===1 && saved.plans[0].duration==='30'){
    saved.plans[0].duration='60'
  }
  return {...saved,...trainingDefaults}
}
$('defaults').onclick=()=>{
  if(!confirm('Reset training parameters and sample cards to the 750-step preset?')) return
  restore(defaultRun(config()))
  $('profiles').value=''
  localStorage.setItem('config',JSON.stringify(config()))
}
function config(){
  const cfg=Object.fromEntries(fields.map(k=>[k,$(k).value]))
  cfg.defaultsVersion=13
  cfg.streaming=$('streaming').checked
  cfg.samples=$('samples').checked
  cfg.baseline=$('baseline').checked
  cfg.plans=[...$('plans').children].map(card=>Object.fromEntries(
    [...card.querySelectorAll('[name]')].map(input=>[input.name,input.type==='checkbox'?input.checked:input.value])
  ))
  cfg.compare=[...$('choices').querySelectorAll(':checked')].map(el=>el.value)
  return cfg
}
function showCheckpointName(){
  const select=$('initial')
  const label=select.selectedOptions[0]?.textContent||''
  select.title=label
  $('checkpointName').textContent=label
  const pen=document.createElement('canvas').getContext('2d')
  pen.font=getComputedStyle(select).font
  $('checkpointName').hidden=pen.measureText(label).width+52<=select.clientWidth
}
$('initial').onchange=showCheckpointName
new ResizeObserver(showCheckpointName).observe($('initial'))
function restore(cfg){
  cfg={songMode:'clips',...cfg}
  if(cfg.trainSeed==null) cfg={...cfg,trainSeed:cfg.seed??7,beta2:0.999}
  for(const k of fields) if(k in cfg && ($(k).tagName!=='SELECT'||[...$(k).options].some(o=>o.value===cfg[k]))) $(k).value=cfg[k]
  clipInfo()
  showCheckpointName()
  $('streaming').checked=cfg.streaming??true
  $('samples').checked=!!cfg.samples
  $('baseline').checked=!!cfg.baseline
  $('plans').replaceChildren()
  for(const plan of cfg.plans||[]) addSample(plan)
  updatePlans()
  $('choices').querySelectorAll('input').forEach(el=>el.checked=cfg.compare?.includes(el.value))
  tracks()
}
function show(id){
  if(id!=='Jobs') stopLive()
  page=id
  document.querySelectorAll('section').forEach(s=>s.classList.toggle('active',s.id===id))
  document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.textContent===id))
  if(id==='Datasets') tracks()
  if(id==='Library') library()
  window.scrollTo(0,0)
}
for(const section of document.querySelectorAll('section')){
  const tab=document.createElement('button')
  tab.textContent=section.id
  tab.onclick=()=>show(section.id)
  document.querySelector('nav').append(tab)
}
function options(id,items){
  const current=$(id).value
  const html=Object.entries(items).map(([k,v])=>'<option value="'+esc(k)+'">'+esc(v)+'</option>').join('')
  if($(id).dataset.content===html) return
  $(id).dataset.content=html
  $(id).innerHTML=html
  if(Object.hasOwn(items,current)) $(id).value=current
}
function player(parent,path){
  const audio=document.createElement('audio')
  audio.controls=true
  audio.preload='metadata'
  audio.src='/file/'+path
  const canvas=document.createElement('canvas')
  canvas.width=620
  canvas.height=80
  parent.append(canvas,audio)
  const pen=canvas.getContext('2d')
  let peaks=[]
  function paint(){
    pen.clearRect(0,0,620,80)
    peaks.forEach((peak,i)=>{
      pen.fillStyle=i/155<audio.currentTime/audio.duration?'#249cef':'#a1a8ad'
      pen.fillRect(i*4,40-peak,3,peak*2)
    })
  }
  const observer=new IntersectionObserver(async entries=>{
    if(!entries[0].isIntersecting) return
    observer.disconnect()
    const ctx=new OfflineAudioContext(1,1,16000)
    const data=await ctx.decodeAudioData(await (await fetch(audio.src)).arrayBuffer())
    const channel=data.getChannelData(0)
    const width=Math.floor(channel.length/155)
    for(let i=0;i<155;i++){
      let peak=0
      for(let j=i*width;j<(i+1)*width;j+=4) peak=Math.max(peak,Math.abs(channel[j]))
      peaks.push(Math.min(39,1+peak*38))
    }
    paint()
  })
  observer.observe(canvas)
  audio.ontimeupdate=paint
  audio.onplay=()=>document.querySelectorAll('audio').forEach(a=>{if(a!==audio)a.pause()})
  canvas.onclick=e=>{if(audio.duration) audio.currentTime=audio.duration*e.offsetX/canvas.clientWidth}
}
const pending=new Map()
function tracks(force=false){
  const dataset=$('dataset').value
  options('trainingDataset',state.datasets)
  $('trainingDataset').value=dataset
  const list=Object.entries(state.tracks).filter(([k,t])=>t.dataset===dataset)
  const counts=role=>list.filter(([,t])=>t.role===role).length
  $('trainingSet').textContent=counts('Train')+' train · '+counts('Validation')+' validation · '+counts('Skip')+' skipped'
  const stamp=dataset+list.map(([k,t])=>k+t.synced+t.tokenized).join('')
  if(!force && stamp===lastTracks) return
  lastTracks=stamp
  $('tracks').replaceChildren()
  for(const [id,t] of list){
    const card=document.createElement('article')
    card.innerHTML='<h2>'+esc(t.name)+'</h2><small>'+(t.synced?'Timed words · ':'')+(t.tokenized?'Audio prepared':'Audio not prepared')+'</small>'
    player(card,id+'.wav')
    card.insertAdjacentHTML('beforeend','<label>Caption<input value="'+esc(t.caption)+'"></label><label>Lyrics<textarea rows="5">'+esc(t.lyrics)+'</textarea></label><div class="bar"><select class="song-role" aria-label="Song role"><option value="Train">Train (Learn from song)</option><option value="Validation">Validation (Evaluate only)</option><option value="Skip">Skip (Exclude from run)</option></select><button>Sync</button><button>Delete</button></div>')
    const [caption,lyrics,role]=card.querySelectorAll('input,textarea,select')
    role.value=t.role
    const edit=()=>{
      Object.assign(t,{caption:caption.value,lyrics:lyrics.value,role:role.value})
      pending.set(id,{cmd:'edit',id,caption:t.caption,lyrics:t.lyrics,role:t.role})
    }
    for(const input of [caption,lyrics,role]){
      input.oninput=edit
      input.onchange=flush
    }
    const [sync,remove]=card.querySelectorAll('button')
    sync.onclick=()=>queue('Sync',id)
    remove.onclick=async()=>{
      if(!confirm('Delete '+t.name+' and its prepared audio?')) return
      await flush()
      await post({cmd:'delete',id})
      await refresh()
    }
    $('tracks').append(card)
  }
}
let saving=Promise.resolve()
function flush(){
  saving=saving.catch(()=>{}).then(async()=>{
    for(const [id,update] of pending){
      await post(update)
      if(pending.get(id)===update) pending.delete(id)
    }
  })
  return saving
}
$('trainingDataset').onchange=()=>{
  $('dataset').value=$('trainingDataset').value
  $('trainError').textContent=''
  tracks()
}
$('dataset').onchange=()=>tracks()
$('renameSet').onclick=async()=>{
  const id=$('dataset').value,previous=state.datasets[id]
  const name=prompt('Rename dataset',previous)?.trim()
  if(!name||name===previous)return
  await post({cmd:'rename_dataset',id,previous,name})
  await refresh()
  notify('Dataset renamed')
}
$('cancelRemove').onclick=()=>$('removeSet').close()
$('deleteSet').onclick=()=>{
  const id=$('dataset').value,previous=state.datasets[id]
  const members=Object.keys(state.tracks).filter(k=>state.tracks[k].dataset===id).sort()
  $('removeDescription').textContent='“'+previous+'” · '+members.length+' song'+(members.length===1?'':'s')+'. This removes the dataset, its audio, lyrics, captions, word timings and prepared tokens.'
  const input=$('confirmName'),button=$('confirmRemove')
  input.value=''
  button.disabled=true
  input.oninput=()=>{button.disabled=input.value!==previous}
  $('removeForm').onsubmit=async e=>{
    e.preventDefault()
    if(button.disabled||input.value!==previous)return
    button.disabled=true
    $('removeSet').close()
    await flush()
    await post({cmd:'delete_dataset',id,previous,members,confirm:previous})
    await refresh()
    const remaining=Object.values(state.tracks)[0]?.dataset
    if(remaining) $('dataset').value=remaining
    tracks(true)
    notify('Deleted “'+previous+'”')
  }
  $('removeSet').showModal()
  input.focus()
}
$('new').onclick=async()=>{
  const name=prompt('Dataset name')
  if(!name?.trim()) return
  const {id}=await post({cmd:'dataset',name})
  await refresh()
  $('dataset').value=id
  tracks()
}
$('apply').onclick=async()=>{
  if(!confirm('Replace every caption in this dataset?')) return
  for(const el of $('tracks').querySelectorAll('input')){
    el.value=$('common').value
    el.oninput()
  }
  await flush()
  notify('Captions saved')
}
async function upload(input,dataset){
  await flush()
  for(const file of input.files){
    notify('Importing '+file.name)
    const data=new FormData()
    data.append('file',file)
    await post(data,'/upload/'+dataset)
  }
  input.value=''
  await refresh()
  notify('Import complete')
}
$('files').onchange=()=>upload($('files'),$('dataset').value)
$('adapterFile').onchange=()=>upload($('adapterFile'),'adapter')
$('accepted').onchange=async()=>{
  if($('accepted').checked){
    await post({cmd:'accept'})
    await refresh()
  }
}
$('saveProfile').onclick=async()=>{
  const name=prompt('Profile name')
  if(name){
    await post({cmd:'profile',name,config:config()})
    await refresh()
  }
}
$('profiles').onchange=()=>{
  const profile=state.profiles[$('profiles').value]
  if(profile) restore(profile)
}
async function queue(kind,id=''){
  await flush()
  if(kind==='Train' && $('samples').checked && config().plans.some(p=>!p.prompt.trim())){
    throw Error('Enter a prompt for each sample.')
  }
  if(!state.accepted){show('Models');notify('Review the model terms first.');return}
  if(['Train','Studio','Compare'].includes(kind)){
    for(const input of document.querySelectorAll('input[type=number]')){
      if(kind==='Train' && input.closest('#Studio')) continue
      if(kind!=='Train' && input.closest('#Training')) continue
      if(!input.checkValidity()){
        show(input.closest('section').id)
        input.reportValidity()
        return
      }
    }
  }
  const target=kind==='Train'?'trainLive':kind==='Models'?'modelLive':null
  const pendingMessage=document.createElement('p')
  if(target){
    pendingMessage.textContent='Submitting job · Waiting for server…'
    $(target).before(pendingMessage)
    window.scrollTo(0,0)
  }
  try{
    const settings=config()
    if(kind==='Studio') settings.keepGpu=$('keepGpu').checked
    const result=await post({cmd:'queue',kind,id,config:settings})
    if(settings.keepGpu) sessionStorage.setItem('gpuSession',result.id)
    else sessionStorage.removeItem('gpuSession')
  }
  finally{pendingMessage.remove()}
  $('jobHistory').value=''
  if(kind!=='Models') show('Jobs')
  else window.scrollTo(0,0)
  await refresh()
}
document.querySelectorAll('[data-job]').forEach(b=>b.onclick=async()=>{
  const training=b.dataset.job==='Train'
  if(training) $('trainError').textContent=''
  b.disabled=true
  try {await queue(b.dataset.job)}
  catch(e){
    if(training) $('trainError').textContent=e.message
    notify(e.message)
  } finally {b.disabled=false}
})
$('jobHistory').onchange=()=>refresh()
const logData=new Map()
const openLogs=new Set()
function screenLog(text=''){
  return text.replace(/\/__modal\/volumes\/[^/\s'"]+/gi,'[storage]')
    .replace(/https?:\/\/[^\s'"]+/gi,'[link]')
    .replace(/\b(?:vo-|ak-|as-|ap-|hf_)[\w-]{6,}/gi,'[private]')
    .replace(/\b[a-f0-9]{32}\b/gi,'[id]')
    .replace(/\bmodal\b/gi,'server')
}
async function updateLog(id,job){
  if(!logData.has(id)) logData.set(id,{offset:0,text:'',decoder:new TextDecoder()})
  const data=logData.get(id)
  if(data.busy || data.done) return
  data.busy=true
  try{
    const active=['Running','Paused','Stopping','Queued'].includes(job.status)
    for(let i=0;i<8;i++){
      const res=await fetch('/logs/'+id+'?offset='+data.offset,{cache:'no-store'})
      if(!res.ok) break
      const bytes=new Uint8Array(await res.arrayBuffer())
      data.offset+=bytes.length
      data.text+=data.decoder.decode(bytes,{stream:true})
      if(!bytes.length){
        if(!active){data.text+=data.decoder.decode();data.done=true}
        break
      }
      if(bytes.length<131072 && active && data.offset%131072!==0) break
    }
    for(const pre of document.querySelectorAll('pre[data-run="'+id+'"]')){
      if(!data.text || pre.textContent===screenLog(data.text)) continue
      const follow=pre.scrollHeight-pre.scrollTop-pre.clientHeight<20
      pre.textContent=screenLog(data.text)
      if(follow) pre.scrollTop=pre.scrollHeight
    }
  }catch(e){console.warn('Log refresh pending',e)}
  finally{data.busy=false}
}
function studioStage(log=''){
  const line=log.split(/[\r\n]+/).reverse().find(l=>l.includes('| pipeline |'))
  if(!line) return log.includes('loading')?'Loading model':'Preparing audio'
  const info=line.split('| pipeline |').pop().trim()
  const match=info.match(/^(plan|music): (\d+) tokens/)
  if(match) return (match[1]==='plan'?'Planning song':'Generating music')+' · '+match[2]+' tokens'
  if(info==='plan: sampling starts') return 'Preparing song plan · First run can take longer'
  if(info.startsWith('plan:')) return 'Planning song'
  if(info.startsWith('DiT window 0-')) return 'Decoding first audio'
  if(info.includes('complete')) return 'Saving song'
  if(info.startsWith('music:')) return 'Generating music'
  if(/decod|render/i.test(info)) return 'Rendering audio'
  return 'Generating audio'
}
function jobCard(id,job,full){
  job={...job,log:screenLog(job.log),progress:screenLog(job.progress)}
  if(job.progress?.endsWith('Training · Starting first step') && job.progress.startsWith('0/')){
    job={...job,progress:'Warm-up · Waiting for the first completed step and loss'}
  }
  const match=job.progress?.match(/^(\d+)\/(\d+) · (.*)$/)
  const download=match?.[3].startsWith('Download')
  const training=match?.[3].startsWith('Training')
  const active=['Running','Queued','Paused','Stopping'].includes(job.status)
  const rendering=active&&job.kind==='Studio'&&match?.[1]==='0'&&match[2]==='1'
  const pct=job.status==='Done'?100:rendering?null:match?Math.min(100,Math.floor(1000*match[1]/match[2])/10):null
  const ready=rendering&&job.config.streaming?job.previewSeconds:0
  const elapsed=job.started?Math.max(0,Math.floor(Date.now()/1000-job.started)):0
  const phase=download?'Download':training?'Training':''
  const title=[job.status,phase,pct===null?'':pct+'%',active&&job.started?Math.floor(elapsed/60)+'m '+elapsed%60+'s':''].filter(Boolean).join(' · ')
  const el=document.createElement('article')
  el.innerHTML='<small>'+esc(title)+'</small><h2>'+esc((job.kind==='Tokenize'?'Prepare audio for training':job.kind)+' · '+job.name)+'</h2><progress max="100"></progress><p></p>'
  if(pct!==null) el.querySelector('progress').value=pct
  if(ready>0) el.querySelector('progress').value=Math.min(100,100*ready/job.config.duration)
  const detail=ready>0?'Audio ready · '+ready+' / '+job.config.duration+'s · '+match[3]:rendering?studioStage(job.log)+' · '+match[3]+' · '+job.config.duration+'s':download?(Math.round((100-pct)*10)/10)+'% left · '+match[3].slice(11):training?'Step '+match[1]+' / '+match[2]+' · '+match[3].slice(11):job.progress
  el.querySelector('p').textContent=detail||(active?'Waiting for worker startup and first log…':'')
  if(['Studio','Compare'].includes(job.kind)&&job.config.seed!=null)
    el.querySelector('p').textContent+=' · Seed '+job.config.seed
  if(active&&!full&&job.log){
    const line=document.createElement('div')
    line.textContent=job.log.trim().split(/[\r\n]+/).pop()
    el.append(line)
  }
  if(job.status==='Failed'){
    const reason=document.createElement('p')
    reason.className='failure'
    reason.textContent=job.log?.trim().split('\n').pop()||'Worker stopped before returning a log.'
    el.append(reason)
    const remove=document.createElement('button')
    remove.textContent='Remove from history'
    remove.onclick=async()=>{
      if(!confirm('Remove this failed job from history? Songs, checkpoints and files will be kept.')) return
      remove.disabled=true
      try {
        await post({cmd:'remove_failed',id})
        logData.delete(id)
        if($('jobHistory').value===id) $('jobHistory').value=''
        await refresh()
      } catch(e){notify(e.message);remove.disabled=false}
    }
    el.append(remove)
  }
  const controls=job.status==='Running'?['pause','stop']:job.status==='Paused'?['resume','stop']:job.status==='Queued'?['stop']:[]
  for(const cmd of controls){
    const button=document.createElement('button')
    button.textContent=cmd
    button.onclick=async()=>{await post({cmd,id});await refresh()}
    el.append(button)
  }
  if(full&&job.metrics?.length){
    drawLoss(el,id,job)
  }
  if(full&&(active||job.log||logData.has(id))){
    const log=document.createElement('pre')
    log.dataset.run=id
    log.textContent=screenLog(logData.get(id)?.text)||job.log||'Waiting for worker output…'
    const toggle=document.createElement('button')
    const display=()=>{
      log.hidden=!openLogs.has(id)
      toggle.textContent=(log.hidden?'Show ':'Hide ')+(active?'live log':'run log')
      toggle.setAttribute('aria-expanded',String(!log.hidden))
      if(!log.hidden) log.scrollTop=log.scrollHeight
    }
    toggle.onclick=()=>{if(openLogs.has(id))openLogs.delete(id);else openLogs.add(id);display()}
    el.append(toggle,log)
    display()
    if(openLogs.has(id)) updateLog(id,job)
  }
  return el
}
var liveContext, liveKey, liveAvailable
let liveTotal=60,liveReady=0,livePosition=0,scrubbing=false
const liveClock=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0')
const seek=$('liveSeek')
function updateTimeline(){
  const pos=scrubbing?Math.min(Number(seek.value),liveReady):livePosition
  const duration=Math.max(liveTotal,liveReady,.1)
  seek.disabled=!liveReady
  seek.max=duration
  if(!scrubbing)seek.value=pos
  seek.style.setProperty('--played',100*pos/duration+'%')
  seek.style.setProperty('--ready',100*liveReady/duration+'%')
  $('liveTime').textContent=liveClock(pos)+' / '+liveClock(duration)
  $('liveReady').textContent=liveClock(liveReady)+' ready'
  seek.setAttribute('aria-valuetext',liveClock(pos)+' of '+liveClock(duration))
}
seek.oninput=()=>{
  scrubbing=true
  if(+seek.value>liveReady)seek.value=liveReady
  updateTimeline()
}
seek.onpointercancel=()=>{scrubbing=false;updateTimeline()}
seek.onchange=()=>{
  const pos=Math.min(Number(seek.value),Math.max(0,liveReady-.1))
  scrubbing=false
  if(liveContext)liveContext.close()
  liveContext=null
  startListening(pos)
}
function trackPlayback(ctx){
  if(ctx!==liveContext)return
  const queue=ctx.schedule
  while(queue.length&&ctx.currentTime>=queue[0].end){
    livePosition=queue.shift().until
  }
  if(queue.length&&ctx.currentTime>=queue[0].start){
    livePosition=queue[0].until-(queue[0].end-ctx.currentTime)
  }
  updateTimeline()
  requestAnimationFrame(()=>trackPlayback(ctx))
}
function stopLive(message=''){
  if(liveContext) liveContext.close()
  liveContext=null
  livePosition=0
  scrubbing=false
  updateTimeline()
  $('listen').textContent='Listen live'
  $('listenStatus').textContent=message
  $('livePanel').hidden=!liveAvailable
}
function livePanel(key,j){
  liveAvailable=j?.kind==='Studio'&&j.config.streaming&&['Running','Queued','Paused'].includes(j.status)
  if(key!==liveKey||(!liveAvailable&&j?.status!=='Done')) stopLive()
  if(liveContext&&liveAvailable&&!liveContext.hasFrames) $('listenStatus').textContent=studioStage(j.log)+' · Waiting for audio…'
  if(key!==liveKey)liveReady=0
  liveKey=key
  if(liveAvailable||liveContext){
    liveTotal=Number(j.config.duration)||60
    liveReady=Math.max(liveReady,Number(j.previewSeconds)||0)
    if(j.status==='Done')liveReady=liveTotal
    updateTimeline()
  }
  $('livePanel').hidden=!liveAvailable&&!liveContext
}
document.addEventListener('play',()=>{if(liveContext)stopLive()},true)
$('listen').onclick=()=>liveContext?stopLive():startListening(0)
async function startListening(position){
  document.querySelectorAll('audio').forEach(a=>a.pause())
  const key=liveKey
  let ctx
  try{
    ctx=liveContext=new AudioContext()
    ctx.schedule=[]
    livePosition=position
    trackPlayback(ctx)
    $('listen').textContent='Stop listening'
    $('listenStatus').textContent='Waiting for first audio…'
    await ctx.resume()
    let frame=Math.floor(position*48000),next=0,end=false
    while(ctx===liveContext){
      if(end&&ctx.currentTime>=next) return stopLive()
      if(!end&&next-ctx.currentTime<10){
        const res=await fetch('/preview/'+key+'?frame='+frame,{cache:'no-store'})
        if(!res.ok) throw Error('Preview unavailable')
        const pcm=new Int16Array(await res.arrayBuffer())
        if(ctx!==liveContext)return
        end=res.headers.get('X-End')==='1'
        if(pcm.length){
          ctx.hasFrames=true
          const buf=ctx.createBuffer(2,pcm.length/2,48000)
          for(let c=0;c<2;c++){
            const channel=buf.getChannelData(c)
            for(let i=0;i<channel.length;i++) channel[i]=pcm[2*i+c]/32768
          }
          const source=ctx.createBufferSource()
          source.buffer=buf
          source.connect(ctx.destination)
          next=Math.max(ctx.currentTime+.08,next)
          source.start(next)
          next+=buf.duration
          frame+=buf.length
          ctx.schedule.push({start:next-buf.duration,end:next,until:frame/48000})
          liveReady=Math.max(liveReady,frame/48000)
          if(end)liveTotal=liveReady=frame/48000
        }
      }
      if(ctx.hasFrames) $('listenStatus').textContent=next>ctx.currentTime?'Playing':'Buffering…'
      await new Promise(resolve=>setTimeout(resolve,800))
    }
  }catch(e){if(ctx===liveContext)stopLive('Live playback unavailable. Try again.')}
}
function showRenders(target,job){
  const box=$(target)
  const paths=(job?.outputs||[]).filter(path=>path.endsWith('.wav'))
  const stamp=JSON.stringify(paths)
  if(box.dataset.stamp===stamp) return
  box.dataset.stamp=stamp
  box.replaceChildren()
  for(const path of paths){
    const card=document.createElement('article')
    const title=document.createElement('h2')
    title.textContent=(target==='studioAudio'?'Latest song':'Audio')+' · '+path.split('/').pop()
    card.append(title)
    player(card,path)
    const bar=document.createElement('div')
    bar.className='bar'
    for(const format of ['wav','mp3','flac','ogg','opus']){
      const link=document.createElement('a')
      link.href=format==='wav'?'/file/'+path:'/export/'+path.slice(0,-4)+'/'+format
      link.textContent=format==='wav'?'Download WAV':format.toUpperCase()
      link.download=''
      bar.append(link)
    }
    card.append(bar)
    box.append(card)
  }
}
function library(){
  $('music').replaceChildren()
  for(const job of Object.values(state.jobs).reverse()){
    for(const path of job.outputs.filter(p=>p.endsWith('.wav'))){
      const match=path.match(/(baseline|step-\d+)-sample-(\d+)\.wav$/)
      const settings={...job.config}
      if(match){
        Object.assign(settings,job.config.plans?.[Number(match[2])-1])
        settings.adapter=match[1]==='baseline'?'':path.split('/')[0]+'/'+match[1]+'.safetensors'
      }
      const label=job.name+' · '+path.split('/')[1]
      if(!(label+' '+settings.prompt).toLowerCase().includes($('search').value.toLowerCase())) continue
      const el=document.createElement('article')
      el.innerHTML='<h2>'+esc(label)+'</h2><p>'+esc(settings.prompt)+'</p>'
      player(el,path)
      el.insertAdjacentHTML('beforeend','<div class="bar"><a href="/file/'+path+'" download>Download WAV</a><button>Reuse settings</button></div><details><summary>Lyrics</summary><pre>'+esc(settings.sampleLyrics)+'</pre></details>')
      for(const format of ['mp3','flac','ogg','opus']){
        const link=document.createElement('a')
        link.href='/export/'+path.slice(0,-4)+'/'+format
        link.textContent=format.toUpperCase()
        link.download=''
        el.querySelector('.bar').append(link)
      }
      el.querySelector('button').onclick=()=>{restore(settings);show('Studio')}
      $('music').append(el)
    }
  }
  if(!$('music').children.length) $('music').textContent='No matching renders yet.'
}
$('search').oninput=library
setInterval(async()=>{
  const id=sessionStorage.getItem('gpuSession')
  if(!id||!state?.gpu.startsWith('Modal'))return
  try{
    const r=await post({id},'/gpu-session')
    if(!r.active&&id===sessionStorage.getItem('gpuSession'))sessionStorage.removeItem('gpuSession')
  }catch(e){console.warn('GPU session renewal pending')}
},15000)
function gpuSession(data){
  const cloud=data.gpu.startsWith('Modal')
  $('keepHint').textContent=cloud?'':'Reuses GPU memory until you unload, switch models or exit.'
  const id=data.loaded
  const busy=Object.values(data.jobs).some(j=>['Running','Queued','Paused','Stopping'].includes(j.status))
  for(const box of document.querySelectorAll('.gpuSession')){
    const stamp=id&&!busy?id:''
    if(box.dataset.key===stamp)continue
    box.dataset.key=stamp
    box.replaceChildren()
    if(!stamp)continue
    const line=document.createElement('article')
    line.className='bar'
    const info=document.createElement('strong')
    info.textContent='Model on GPU'
    const button=document.createElement('button')
    button.textContent='Unload model'
    button.onclick=async()=>{
      button.disabled=true
      try{
        await post({id,stop:true},'/gpu-session')
        sessionStorage.removeItem('gpuSession')
        $('keepGpu').checked=false
        notify('Unload requested')
        await refresh()
      }finally{button.disabled=false}
    }
    line.append(info,button)
    box.append(line)
  }
}
let refreshing=Promise.resolve()
function refresh(){
  refreshing=refreshing.catch(()=>{}).then(async()=>{
    const data=await (await fetch('/state')).json()
    const first=!state
    const changed=state&&Object.keys(data.tracks).some(id=>state.tracks[id]?.lyrics!==data.tracks[id].lyrics)
    state=data
    const allJobs=Object.entries(state.jobs).reverse().sort((a,b)=>{
      const priority=j=>['Running','Paused','Stopping','Queued'].includes(j.status)?1:0
      return priority(b[1])-priority(a[1]) || (b[1].started||0)-(a[1].started||0)
    })
    const jobs=allJobs.filter(([,j])=>!j.archived)
    $('historyLabel').hidden=jobs.length<2
    options('jobHistory',{'':'Current / latest job',...Object.fromEntries(jobs.map(([id,j])=>[id,
      [j.kind,j.name,j.status,j.started?new Date(j.started*1000).toLocaleString():id.slice(0,6)].join(' · ')]))})
    const counts=new Map()
    for(const t of Object.values(state.tracks)) counts.set(t.dataset,(counts.get(t.dataset)||0)+1)
    options('dataset',Object.fromEntries(Object.entries(state.datasets).map(([id,name])=>[id,name+' ('+(counts.get(id)||0)+')'])))
    options('profiles',{'':'Load profile',...Object.fromEntries(Object.keys(state.profiles).map(k=>[k,k]))})
    $('accepted').checked=state.accepted
    $('accepted').disabled=state.accepted
    $('root').textContent=state.root
    $('hardware').textContent=(state.engine?'Engine installed':'Library mode')+' · '+state.gpu.replace(/^Modal · /,'')
    gpuSession(state)
    renderHardware(state.loaded&&state.hardware.mode==='idle'?{mode:'resident'}:state.hardware)
    $('summary').innerHTML=[['Songs',Object.keys(state.tracks).length],['Datasets with songs',new Set(Object.values(state.tracks).map(t=>t.dataset)).size],['Running',jobs.filter(([,j])=>j.status==='Running').length]].map(([key,n])=>'<div><b>'+n+'</b>'+key+'</div>').join('')
    for(const [target,kind] of [['jobs',''],['modelLive','Models'],['trainLive','Train']]){
      const box=$(target)
      const old=new Map([...box.querySelectorAll('pre[data-run]')].map(pre=>[pre.dataset.run,
        pre.scrollHeight-pre.clientHeight-pre.scrollTop<20?null:pre.scrollTop]))
      const selected=jobs.filter(([id,j])=>kind?j.kind===kind:(!$('jobHistory').value||id===$('jobHistory').value)).slice(0,1)
      if(target==='jobs'){showRenders('jobAudio',selected[0]?.[1]);livePanel(...(selected[0]||[]))}
      box.replaceChildren(...selected.map(([id,j])=>jobCard(id,j,true)))
      for(const pre of box.querySelectorAll('pre[data-run]')) pre.scrollTop=old.get(pre.dataset.run)??pre.scrollHeight
    }
    showRenders('studioAudio',jobs.find(([,j])=>j.kind==='Studio'&&j.outputs.some(path=>path.endsWith('.wav')))?.[1])
    $('recent').replaceChildren(...jobs.filter(([,j],i)=>!i||j.kind!=='Models'||j.status!=='Done').slice(0,3).map(([id,j])=>jobCard(id,j,false)))
    if(!jobs.length) $('recent').textContent='Start in Models, then add songs in Datasets.'
    const stamp=JSON.stringify(allJobs.map(([id,j])=>[id,j.outputs]))
    if(stamp!==lastOutputs){
      lastOutputs=stamp
      const adapters={'':'Base model'}
      const trainingOptions={'':'lm/model.safetensors · ACE Music V1 Flash (BF16)'}
      $('weights').replaceChildren()
      for(const [id,j] of allJobs){
        for(const path of j.outputs.filter(p=>p.endsWith('.safetensors'))){
          const filename=j.kind==='Import'?j.name:path.split('/')[1]
          const run=j.kind==='Import'?'Imported':j.name
          trainingOptions[path]=[filename,run,id.slice(0,5)].filter(Boolean).join(' · ')
          adapters[path]=trainingOptions[path]
          const card=document.createElement('article')
          card.innerHTML='<a href="/file/'+path+'" download="'+esc(filename)+'">'+esc(adapters[path])+' ↓</a>'
          const bar=document.createElement('div')
          bar.className='bar'
          for(const [target,field] of [['Studio','adapter'],['Training','initial']]){
            const button=document.createElement('button')
            button.textContent='Use in '+target
            button.onclick=()=>{
              $(field).value=path
              show(target)
              if(field==='initial') showCheckpointName()
              $(field).scrollIntoView({block:'center'})
              notify('Selected '+filename)
            }
            bar.append(button)
          }
          card.append(bar)
          $('weights').append(card)
        }
      }
      if(!$('weights').children.length) $('weights').textContent='Uploaded LoRAs and saved checkpoints will appear here.'
      const checks=config().compare
      options('adapter',adapters)
      options('initial',trainingOptions)
      showCheckpointName()
      $('choices').innerHTML=Object.entries(adapters).map(([path,title])=>'<label><input type="checkbox" value="'+esc(path)+'" '+(checks.includes(path)?'checked':'')+'> '+esc(title)+'</label>').join('')
      if(page==='Library') library()
    }
    if(first){
      const previous=sessionStorage.getItem('gpuSession')
      if(previous&&(data.loaded===previous||data.jobs[previous]?.status==='Running')) $('keepGpu').checked=true
      const draft=loadDraft()
      const modal=data.gpu.startsWith('Modal')
      if(!draft.runtime || (modal && draft.runtime==='nano16' && (draft.defaultsVersion||0)<13)){
        draft.runtime=modal?'nano4':'transformers'
      }
      const populated=[...new Set(Object.values(data.tracks).map(t=>t.dataset))]
      if(!Object.hasOwn(data.datasets,draft.dataset) && populated.length===1) draft.dataset=populated[0]
      restore(draft)
    }
    if(!pending.size&&!$('tracks').contains(document.activeElement)) tracks(changed)
  })
  return refreshing
}
show('Dashboard')
refresh().then(()=>setInterval(async()=>{
  localStorage.setItem('config',JSON.stringify(config()))
  await flush()
  await refresh()
},3000))

function drawLoss(parent,id,job){
  const key='loss-lines-'+id
  const hasValidation=job.metrics.some(p=>Number.isFinite(p[2]))
  const saved=localStorage.getItem(key)||'12'
  const selected=[1,2].filter(n=>saved.includes(String(n))&&(n===1||hasValidation))
  if(!selected.length) selected.push(1)
  const el=document.createElement('div')
  parent.append(el)
  const toggles=document.createElement('div')
  toggles.className='loss-lines'
  for(const n of [1,2]){
    const label=document.createElement('label')
    const input=document.createElement('input')
    input.type='checkbox'
    input.checked=selected.includes(n)
    input.disabled=n===2&&!hasValidation
    input.onchange=()=>{
      const visible=[1,2].filter(i=>toggles.children[i-1].firstChild.checked)
      if(!visible.length){
        if(!hasValidation){input.checked=true;return}
        visible.push(3-n)
      }
      localStorage.setItem(key,visible.join(''))
      const holder=document.createElement('div')
      drawLoss(holder,id,job)
      el.replaceWith(holder.firstChild)
    }
    label.append(input,n===1?'Training loss':'Validation loss')
    toggles.append(label)
  }
  el.append(toggles)
  const points=job.metrics
  const best=points.filter(p=>Number.isFinite(p[2])).reduce((a,p)=>!a||a[2]>p[2]?p:a,null)
  const graph=document.createElement('canvas')
  graph.width=1200
  graph.height=510
  graph.style.cssText='height:auto;cursor:default'
  const ctx=graph.getContext('2d')
  ctx.fillStyle='#ffffff'
  ctx.fillRect(0,0,1200,510)
  const top=Math.ceil(points.reduce((m,p)=>Math.max(m,...selected.map(n=>p[n]??0)),1)*1.06)
  const end=points.at(-1)[0]
  const x=step=>88+1040*step/end
  const y=value=>427-330*value/top
  ctx.font='25px system-ui'
  ctx.fillStyle='#0969c3'
  if(selected.includes(1)) ctx.fillText('Training loss',50,48)
  ctx.fillStyle='#25377a'
  if(selected.includes(2)) ctx.fillText('Validation loss',selected.includes(1)?270:50,48)
  ctx.fillStyle='#414247'
  ctx.strokeStyle='#dedfe2'
  for(let i=0;i<=4;i++){
    const value=top*i/4
    ctx.beginPath()
    ctx.moveTo(88,y(value))
    ctx.lineTo(1128,y(value))
    ctx.stroke()
    ctx.fillText(String(+value.toFixed(2)),10,y(value)+8)
    const step=Math.round(end*i/4)
    if(end>=4||i===4)ctx.fillText(String(step),x(step)-12,468)
  }
  ctx.fillText('Step',578,501)
  for(const column of selected){
    ctx.fillStyle=ctx.strokeStyle=column===1?'#168fe0':'#25377a'
    ctx.lineWidth=4
    ctx.beginPath()
    for(const p of points){
      if(p[column]!=null){
        ctx.lineTo(x(p[0]),y(p[column]))
        if(column===2||points.length===1)ctx.fillRect(x(p[0])-5,y(p[column])-5,10,10)
      }
    }
    ctx.stroke()
  }
  if(best&&selected.includes(2)){
    ctx.fillStyle='#995300'
    ctx.beginPath()
    ctx.arc(x(best[0]),y(best[2]),10,0,2*Math.PI)
    ctx.fill()
    const caption='Best validation · Step '+best[0]+' · '+best[2].toFixed(4)
    ctx.fillText(caption,630,48)
    const tag=document.createElement('p')
    tag.style.color='#995300'
    tag.textContent=caption
    el.append(tag)
  }
  el.append(graph)
  const bar=document.createElement('div')
  bar.className='bar'
  const png=document.createElement('button')
  png.textContent='Save graph PNG'
  png.onclick=()=>{
    const link=document.createElement('a')
    link.href=graph.toDataURL('image/png')
    link.download='loss-'+id.slice(0,8)+'.png'
    link.click()
  }
  bar.append(png)
  bar.insertAdjacentHTML('beforeend','<a href="/metrics/'+id+'.csv" download>Export CSV</a>')
  if(best&&job.outputs.includes(id+'/best.safetensors')){
    bar.insertAdjacentHTML('beforeend','<a href="/file/'+id+'/best.safetensors" download>Download best ↓</a>')
  }
  el.append(bar)
}

function addSample(plan){
  if($('plans').children.length>=8) return
  const card=document.createElement('details')
  card.open=true
  card.innerHTML='<summary></summary><label>Prompt<input name="prompt"></label><label>Lyrics<textarea rows="4" name="sampleLyrics"></textarea></label><div class="grid"></div><label><input name="randomSeed" type="checkbox"> Random seed</label><div class="bar"><button>Copy Studio settings</button><button>Remove</button></div>'
  for(const field of $('generation').children){
    const copy=field.cloneNode(true)
    const input=copy.querySelector('input')
    if(input.id==='seed'){
      copy.querySelector('button').remove()
      copy.className=''
      copy.firstChild.textContent='Seed'
      input.min='0'
    }
    input.name=input.id
    input.removeAttribute('id')
    card.querySelector('.grid').append(copy)
  }
  const random=card.querySelector('[name=randomSeed]')
  const seed=card.querySelector('[name=seed]')
  random.onchange=()=>seed.disabled=random.checked
  function populate(data){
    for(const input of card.querySelectorAll('[name]')){
      if(input===random) random.checked=!!data?.randomSeed
      else input.value=data?.[input.name]??$(input.name).value
    }
    if(seed.value==='-1'){random.checked=true;seed.value='0'}
    random.onchange()
  }
  populate(plan)
  const [copy,remove]=card.querySelectorAll('button')
  copy.onclick=()=>populate()
  remove.onclick=()=>{card.remove();updatePlans()}
  $('plans').append(card)
  updatePlans()
}
function updatePlans(){
  const enabled=$('samples').checked
  $('samplePanel').hidden=$('samplePanel').disabled=!enabled
  const cards=$('plans').children
  if(enabled&&!cards.length){addSample();return}
  Array.from(cards).forEach((card,index)=>{
    card.querySelector('summary').textContent='Sample '+(index+1)
    card.querySelectorAll('button')[1].disabled=cards.length===1
  })
  $('addSample').disabled=cards.length>=8
  const saves=Math.ceil(Number($('steps').value)/Number($('save').value))
  const total=(saves+Number($('baseline').checked))*cards.length
  $('estimate').textContent=cards.length+'/8 per save · '+(Number.isFinite(total)?total:'—')+' renders'
}
$('samples').onchange=updatePlans
$('addSample').onclick=()=>addSample()
for(const key of ['steps','save','baseline']) $(key).oninput=updatePlans

function renderHardware(h={}) {
  const remote=h.mode==='worker'
  const metric=(label,value,pct)=>'<div><span>'+label+'</span><b>'+esc(value)+'</b>'+
    (pct==null?'':'<progress max="100" value="'+Number(pct)+'"></progress>')+'</div>'
  let html='<small>SERVER RESOURCES</small>'
  if(h.mode==='resident') html+=' · Model on GPU'
  else if(h.mode==='idle') html+=' · GPU on demand · No active job'
  else if(!h.at) html+=' · Waiting for readings…'
  else {
    const cpu=h.cpu==null?'—':remote?Math.round(h.cpu*100)+'%':Math.round(h.cpu)+'%'
    const devices=h.devices.length?h.devices:[{name:'GPU telemetry unavailable'}]
    for(const d of devices) {
      const vram=d.total&&d.used!=null
      html+='<div class="device">'+esc(d.name)+'</div><div class="readings">'+
        metric(remote?'Worker CPU':'CPU',cpu,remote?null:h.cpu)+
        metric('GPU',d.usage==null?'—':d.usage+'%',d.usage)+
        metric('VRAM',vram?(d.used/1024).toFixed(1)+' / '+(d.total/1024).toFixed(1)+' GiB':'—',vram?100*d.used/d.total:null)+'</div>'
    }
    if(remote) html+='<span>Worker CPU · 100% = one full core</span>'
  }
  document.querySelectorAll('.resources').forEach(el=>el.innerHTML=html)
}
